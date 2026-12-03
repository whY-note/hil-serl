"""Bounded transport adapter for the pinned Agentlace TrainerClient.

Upstream resets failed REQ sockets with infinite linger, which can block context
termination forever after sending to an unavailable server. Keep TrainerClient's
update/publication/statistics protocol and replace only its initialization and
REQ transport. No upstream global classes are patched.
"""
from dataclasses import asdict
import json
import logging
import time

import zmq
from agentlace.internal.utils import compute_hash
from agentlace.trainer import TrainerClient
from agentlace.zmq_wrapper.req_rep import ReqRepClient


class _BoundedReqRepClient(ReqRepClient):
    def reset_socket(self):
        if self.socket is not None:
            self.socket.setsockopt(zmq.LINGER, 0)
        super().reset_socket()
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)

    def send_msg(self, request, wait_for_response=True):
        deadline = getattr(self, 'startup_deadline', None)
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self.timeout_ms = min(self.timeout_ms, max(1, int(remaining * 1000)))
            self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
            self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        return super().send_msg(request, wait_for_response=wait_for_response)


class BoundedTrainerClient(TrainerClient):
    def __init__(self, server_ip, config, data_stores, timeout_ms, deadline):
        # Same attributes/protocol as Agentlace cf2c337; TrainerClient methods
        # handle all subsequent datastore updates and callback subscriptions.
        self.client_name = 'actor_env'
        self.server_ip, self.config = server_ip, config
        self.request_types = set(config.request_types)
        self.data_store = None
        self.data_stores_map = data_stores
        self.update_thread = None
        self.broadcast_client = None
        self.last_request_time = 0
        self.log_level = logging.INFO
        self.req_rep_client = _BoundedReqRepClient(server_ip, config.port_number,
                                                   timeout_ms=timeout_ms)
        self.req_rep_client.startup_deadline = deadline
        response = self.req_rep_client.send_msg({'type': 'hash'})
        if response is None:
            raise ConnectionError('Failed to connect to server')
        config_json = json.dumps(asdict(config), separators=(',', ':'))
        if compute_hash(config_json) != compute_hash(response['payload']):
            raise ValueError('Incompatible config with learner server')
        if not self.update():
            raise ConnectionError('Failed to initialize server data stores')
        self.req_rep_client.startup_deadline = None
        self.req_rep_client.timeout_ms = timeout_ms
        self.req_rep_client.socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.req_rep_client.socket.setsockopt(zmq.SNDTIMEO, timeout_ms)

    def update(self):
        if self.data_store is not None:
            return super().update()
        for name in self.data_stores_map:
            from_id = self.get_server_last_update_id(name)
            if from_id is None or not self.update_datastore(name, from_id):
                return False
        return bool(self.data_stores_map)

    def update_datastore(self, name, from_id, confirm_update=False):
        store = self.data_stores_map[name]
        if not hasattr(store, 'snapshot'):
            return super().update_datastore(name, from_id, confirm_update)
        last_id, rows = store.snapshot(from_id)
        if not rows:
            return True
        # Upstream _update_ds returns success even when send_msg timed out.
        # Keep rows until an actual ACK and bind the packet ID to its snapshot.
        response = self.req_rep_client.send_msg({
            'type': 'datastore', 'store_name': name,
            'payload': {'data': rows, 'last_id': last_id},
        })
        if not isinstance(response, dict) or response.get('success') is not True:
            return False
        if confirm_update:
            acknowledged = self.get_server_last_update_id(name)
            if acknowledged is None or acknowledged < last_id:
                return False
        store.acknowledge(last_id)
        return True
