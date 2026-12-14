"""A connect that ends without handing its protocol to the Channel must not
leave that protocol's keepalive timers armed.

The event loop calls connection_made(), which arms the keepalive ping timer,
before create_connection() returns. When the connect is cancelled in between,
uvloop can close the socket without calling connection_lost(), whether the
transport still reports itself open or already reports itself closing. The
fake create_connection() below parks at that point and never calls
connection_lost(). The transports stand in for those two states. They pin
which calls the cleanup makes, not what a real loop does with them.
"""
import asyncio
from unittest.mock import patch

import pytest
from h2.config import H2Configuration
from h2.connection import H2Connection

from grpclib.client import Channel
from grpclib.config import Configuration

from stubs import TransportStub


class _TransportClosedUnderneath(TransportStub):
    """uvloop's TLS transport once the loop has closed its socket directly:
    it reports itself open, and close() starts a TLS shutdown that writes to
    the closed socket. abort() is what stops it."""
    aborted = False
    wrote_to_closed_socket = False

    def is_closing(self):
        return self.aborted

    def abort(self):
        self.aborted = True

    def close(self):
        if not self.aborted:
            self.wrote_to_closed_socket = True


class _TransportReportingClosing(TransportStub):
    """A transport that reports itself closing. asyncio follows with
    connection_lost(). uvloop does not when the peer closed first and the
    cancelled connect then closed the socket directly."""
    aborted = False

    def is_closing(self):
        return True

    def abort(self):
        self.aborted = True


def _connect_parking_first(loop, made, parked, first_transport):
    async def create_connection(protocol_factory, *args, **kwargs):
        protocol = protocol_factory()
        transport_type = TransportStub if made else first_transport
        transport = None
        if transport_type is not None:
            peer = H2Connection(H2Configuration(client_side=False))
            peer.initiate_connection()
            transport = transport_type(peer)
            protocol.connection_made(transport)
        made.append((protocol, transport))
        if len(made) == 1:
            parked.set()
            await asyncio.Future()
        return transport, protocol

    return patch.multiple(
        loop,
        create_connection=create_connection,
        create_unix_connection=create_connection,
    )


async def _cancel_parked_connect(loop, channel, parked, before_cancel=None):
    task = loop.create_task(channel.__connect__())
    await parked.wait()
    if before_cancel is not None:
        before_cancel()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
@pytest.mark.parametrize('dial', [
    pytest.param({}, id='tcp'),
    pytest.param({'path': 'unowned.sock'}, id='unix'),
])
async def test_connect_cancelled_after_socket_closed_underneath(loop, dial):
    made, parked = [], asyncio.Event()
    channel = Channel(config=Configuration(_keepalive_time=60), **dial)

    with _connect_parking_first(
        loop, made, parked, _TransportClosedUnderneath,
    ):
        await _cancel_parked_connect(loop, channel, parked)

    (protocol, transport), = made
    assert protocol.connection._ping_handle.cancelled()
    assert transport.aborted
    assert not transport.wrote_to_closed_socket
    assert channel._protocol is None
    assert channel._connecting is None


@pytest.mark.asyncio
@pytest.mark.parametrize('ping_sent', [False, True])
async def test_connect_cancelled_while_transport_closing(loop, ping_sent):
    made, parked = [], asyncio.Event()
    channel = Channel(config=Configuration(
        _keepalive_time=60, _keepalive_permit_without_calls=True,
    ))

    def before_cancel():
        if ping_sent:
            connection = made[0][0].connection
            # The timer fired: its handle is spent, and _ping() arms the next.
            connection._ping_handle.cancel()
            connection._ping()

    with _connect_parking_first(
        loop, made, parked, _TransportReportingClosing,
    ):
        await _cancel_parked_connect(loop, channel, parked, before_cancel)

    (protocol, transport), = made
    ping_timeout = protocol.connection._close_by_ping_handler
    assert protocol.connection._ping_handle.cancelled()
    assert (ping_timeout is not None) is ping_sent
    assert ping_timeout is None or ping_timeout.cancelled()
    assert not transport.aborted
    assert not protocol.handler.connection_lost

    # A loop that goes on to call connection_lost() can deliver data first.
    already_read = transport._connection.data_to_send()
    assert already_read
    protocol.data_received(already_read)
    protocol.connection_lost(None)
    assert protocol.handler.connection_lost


@pytest.mark.asyncio
async def test_connect_cancelled_before_connection_made(loop):
    made, parked = [], asyncio.Event()
    channel = Channel(config=Configuration(_keepalive_time=60))

    with _connect_parking_first(loop, made, parked, None):
        await _cancel_parked_connect(loop, channel, parked)

    assert channel._protocol is None


@pytest.mark.asyncio
async def test_connect_after_cancelled_connect_stays_open(loop):
    made, parked = [], asyncio.Event()
    channel = Channel(config=Configuration(_keepalive_time=60))

    with _connect_parking_first(loop, made, parked, _TransportClosedUnderneath):
        await _cancel_parked_connect(loop, channel, parked)
        protocol = await channel.__connect__()

    try:
        assert protocol is made[1][0]
        assert not protocol.connection._ping_handle.cancelled()
        assert not protocol.connection.is_closing()
    finally:
        channel.close()
