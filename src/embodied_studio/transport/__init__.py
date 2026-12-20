"""WebSocket RPC between the simulator, Studio and the evaluated-model service.

Frames are msgpack maps. The service exposes named model-host methods (``call``);
the client keeps one connection with keepalive, bounded reconnects and
exactly-once replay of retried requests.
"""
