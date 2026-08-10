"""Server-side flow-control accounting when a request is reset before its
handler task ever runs.

If HEADERS + DATA + RST_STREAM for one stream are parsed from a single
``data_received()`` call, every event is processed synchronously in that
callback while the ``request_handler`` task created for the stream is still
in the loop's ready queue.  ``Handler.cancel()`` then cancels a task that has
never had its first step, which (per asyncio semantics) never enters the
coroutine at all: ``request_handler``'s ``finally: release_stream()`` never
runs, the stream stays registered, and the DATA bytes charged against the
connection-level inbound flow-control window are never acknowledged.  The
lost credit is permanent and accumulates per connection until no DATA can be
delivered on any stream.

These tests drive the server ``H2Protocol`` directly with bytes produced by a
real client-side ``h2`` connection so that frame batching is exact.
"""
import asyncio
import struct

import pytest

import h2.config
import h2.connection
import h2.errors

from grpclib.const import Cardinality
from grpclib.const import Handler as MethodHandler
from grpclib.encoding.base import CodecBase
from grpclib.events import _DispatchServerEvents
from grpclib.protocol import H2Protocol
from grpclib.server import Handler


class _RawCodec(CodecBase):
    __content_subtype__ = 'proto'

    def encode(self, message, message_type):
        return bytes(message)

    def decode(self, data, message_type):
        return bytes(data)


class _Transport(asyncio.Transport):
    def __init__(self):
        super().__init__()
        self.out = bytearray()
        self._closing = False

    def write(self, data):
        self.out += data

    def is_closing(self):
        return self._closing

    def close(self):
        self._closing = True

    def get_extra_info(self, name, default=None):
        return default


REQUEST_HEADERS = [
    (':method', 'POST'),
    (':scheme', 'http'),
    (':path', '/svc/Method'),
    (':authority', 'localhost'),
    ('te', 'trailers'),
    ('content-type', 'application/grpc+proto'),
]


def _grpc_frame(payload: bytes) -> bytes:
    return struct.pack('?', False) + struct.pack('>I', len(payload)) + payload


def _deficit(proto: H2Protocol) -> int:
    manager = proto.connection._connection \
        ._inbound_flow_control_window_manager
    return manager.max_window_size - (manager.current_window_size
                                      + manager._bytes_processed)


class _Env:
    def __init__(self, config):
        self.handler_log = []

        async def method(stream):
            self.handler_log.append('started')
            async for message in stream:
                self.handler_log.append(len(message))
            await stream.send_message(b'ok')

        mapping = {
            '/svc/Method': MethodHandler(
                method, Cardinality.STREAM_STREAM, bytes, bytes,
            ),
        }
        self.handler = Handler(
            mapping, _RawCodec(), None, _DispatchServerEvents(),
        )
        h2_config = h2.config.H2Configuration(
            client_side=False,
            header_encoding='ascii',
            validate_inbound_headers=False,
            validate_outbound_headers=False,
            normalize_inbound_headers=False,
            normalize_outbound_headers=False,
        )
        self.proto = H2Protocol(self.handler, config.__for_server__(),
                                h2_config)
        self.transport = _Transport()
        self.proto.connection_made(self.transport)

        self.client = h2.connection.H2Connection(
            config=h2.config.H2Configuration(client_side=True,
                                             header_encoding='ascii'),
        )
        self.client.initiate_connection()
        self.proto.data_received(self.client.data_to_send())
        self._pump()

    def _pump(self):
        out = bytes(self.transport.out)
        self.transport.out.clear()
        if out:
            self.client.receive_data(out)
            self.proto.data_received(self.client.data_to_send())

    def send_request(self, stream_id: int, payload: bytes,
                     *, reset_in_same_batch: bool) -> bytes:
        """Returns the reset frame bytes when they are NOT sent in-batch."""
        self.client.send_headers(stream_id, REQUEST_HEADERS)
        framed = _grpc_frame(payload)
        for i in range(0, len(framed), 16384):
            self.client.send_data(stream_id, framed[i:i + 16384])
        if reset_in_same_batch:
            self.client.reset_stream(
                stream_id, error_code=h2.errors.ErrorCodes.CANCEL,
            )
            self.proto.data_received(self.client.data_to_send())
            self._pump()
            return b''
        else:
            self.proto.data_received(self.client.data_to_send())
            self._pump()
            self.client.reset_stream(
                stream_id, error_code=h2.errors.ErrorCodes.CANCEL,
            )
            return self.client.data_to_send()


@pytest.mark.asyncio
async def test_reset_in_same_read_batch_returns_credit(config):
    env = _Env(config)
    await asyncio.sleep(0.01)
    payload = b'x' * 100_000

    for stream_id in (1, 3, 5):
        env.send_request(stream_id, payload, reset_in_same_batch=True)
    await asyncio.sleep(0.05)

    # the handler never ran for any of these streams ...
    assert env.handler_log == []
    # ... yet every stream must be released and every DATA byte acknowledged
    assert not env.proto.processor.streams
    assert _deficit(env.proto) == 0

    # and the connection must still deliver DATA for a healthy stream
    env.send_request(7, b'y' * 1000, reset_in_same_batch=False)
    await asyncio.sleep(0.05)
    assert 'started' in env.handler_log


@pytest.mark.asyncio
async def test_reset_after_handler_started_still_clean(config):
    env = _Env(config)
    await asyncio.sleep(0.01)
    payload = b'x' * 100_000

    reset_bytes = env.send_request(1, payload, reset_in_same_batch=False)
    await asyncio.sleep(0.01)  # handler takes its first steps
    env.proto.data_received(reset_bytes)
    await asyncio.sleep(0.05)

    assert env.handler_log  # handler did run before the reset
    assert not env.proto.processor.streams
    assert _deficit(env.proto) == 0


@pytest.mark.asyncio
async def test_released_stream_second_release_raises_keyerror(config):
    """The done-callback's ``except KeyError`` no-op is load-bearing: it
    relies on ``release_stream`` raising ``KeyError`` for an already-released
    stream.  (A second release cannot over-credit the window either way —
    ``Buffer.unacked_size()`` drains destructively, so it acks 0 — but the
    ``KeyError`` contract is what the callback's absorb depends on.)  If a
    rebased upstream changes release semantics, e.g. makes it idempotent,
    this test fails loudly so the interaction gets re-reviewed."""
    env = _Env(config)
    await asyncio.sleep(0.01)

    captured = []
    orig_accept = env.handler.accept

    def accept(stream, headers, release_stream):
        captured.append(release_stream)
        orig_accept(stream, headers, release_stream)

    env.handler.accept = accept
    reset_bytes = env.send_request(1, b'x' * 100_000,
                                   reset_in_same_batch=False)
    await asyncio.sleep(0.01)  # handler takes its first steps
    env.proto.data_received(reset_bytes)
    await asyncio.sleep(0.05)

    # handler ran, its finally released the stream, and the done-callback's
    # second release was absorbed — with every byte acknowledged exactly once
    assert not env.proto.processor.streams
    assert _deficit(env.proto) == 0
    with pytest.raises(KeyError):
        captured[0]()


@pytest.mark.asyncio
async def test_connection_lost_with_inflight_streams(config):
    """Dropping the connection with both a started (parked mid-stream) and a
    never-started handler in flight: the never-started stream must still be
    released (``processor.streams`` drains), and no release path may write
    to the closed h2 state machine.  The never-started stream carries more
    unacked DATA than h2's WINDOW_UPDATE emission threshold (half the 4 MiB
    connection window), so an ack not guarded by ``is_closing()`` would
    build a real frame for the deleted transport and surface as a loop
    callback error."""
    env = _Env(config)
    await asyncio.sleep(0.01)

    env.send_request(1, b'x' * 100_000, reset_in_same_batch=False)  # parked
    await asyncio.sleep(0.01)
    # second stream: HEADERS+DATA delivered, connection dropped before its
    # handler task gets a first step
    env.client.send_headers(3, REQUEST_HEADERS)
    framed = _grpc_frame(b'x' * 3_000_000)  # > 2 MiB emission threshold
    for i in range(0, len(framed), 16384):
        env.client.send_data(3, framed[i:i + 16384])
    env.proto.data_received(env.client.data_to_send())

    errors = []
    loop = asyncio.get_event_loop()
    prev = loop.get_exception_handler()
    loop.set_exception_handler(lambda l, ctx: errors.append(ctx))
    try:
        env.proto.connection_lost(None)
        await asyncio.sleep(0.05)  # drain cancellations and done-callbacks
    finally:
        loop.set_exception_handler(prev)

    assert errors == []
    assert not env.proto.processor.streams
