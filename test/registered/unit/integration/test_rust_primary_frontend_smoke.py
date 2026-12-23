"""Optional real Rust frontend + production scheduler IPC, without a model.

Set OMNI_FLOW_TOKEN_FRONTEND_SMOKE to the built Rust example executable.
The Python process only drives this CPU protocol probe and startup handshake;
production request orchestration stays inside the Rust engine.
"""
from array import array
import json
import multiprocessing as mp
from multiprocessing.reduction import DupFd
import os
from pathlib import Path
import select
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import msgspec
import zmq

from sglang.srt.integration.external_frontend import ExternalFrontendReady, initialize_external_frontend
from sglang.srt.managers.io_struct import BatchTokenIDOutput, sock_recv
from sglang.srt.managers.scheduler_components.ipc_channels import SchedulerIpcChannels


def exec_frontend(binary, arguments, stdin_fd, stdout_fd):
    stdin_fd, stdout_fd = stdin_fd.detach(), stdout_fd.detach()
    os.dup2(stdin_fd, 0)
    os.dup2(stdout_fd, 1)
    for fd in (stdin_fd, stdout_fd):
        if fd > 2:
            os.close(fd)
    os.execv(binary, [binary, *arguments])


def read_frame(fd):
    line = bytearray()
    while True:
        if not select.select([fd], [], [], 30)[0]:
            raise TimeoutError("Rust frontend protocol probe timed out")
        char = os.read(fd, 1)
        if not char:
            raise RuntimeError("Rust frontend exited before protocol receipt")
        if char == b"\n":
            return json.loads(line)
        line.extend(char)


class TestRustPrimaryFrontend(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("OMNI_FLOW_TOKEN_FRONTEND_SMOKE"), "Rust probe executable not selected")
    def test_native_bind_and_real_scheduler_wire_roundtrip(self):
        self._roundtrip(1)

    @unittest.skipUnless(os.environ.get("OMNI_FLOW_TOKEN_FRONTEND_SMOKE"), "Rust probe executable not selected")
    def test_prefill_only_zero_sample_roundtrip(self):
        self._roundtrip(0)

    def _roundtrip(self, samples):
        binary = str(Path(os.environ["OMNI_FLOW_TOKEN_FRONTEND_SMOKE"]).resolve())
        with TemporaryDirectory() as directory:
            ports = NS(scheduler_input_ipc_name=f"ipc://{directory}/in",
                       tokenizer_ipc_name=f"ipc://{directory}/out", rpc_ipc_name=f"ipc://{directory}/rpc")
            stdin_read, stdin_write = os.pipe()
            stdout_read, stdout_write = os.pipe()
            ledger, channels = [], None
            def initialize(given, owned):
                process = mp.get_context("spawn").Process(target=exec_frontend, args=(binary,
                    ["--scheduler-input", given.scheduler_input_ipc_name,
                     "--tokenizer-output", given.tokenizer_ipc_name],
                    DupFd(stdin_read), DupFd(stdout_write)))
                owned.append(process)  # Register BEFORE start, including failures.
                process.start()
                ready = read_frame(stdout_read)
                if ready.pop("event") != "ready":
                    raise RuntimeError("native startup failed")
                return ExternalFrontendReady(process=process, **ready)
            try:
                initialize_external_frontend(initialize, ports, ledger)
                os.close(stdin_read)
                stdin_read = -1
                os.close(stdout_write)
                stdout_write = -1
                channels = SchedulerIpcChannels.create(port_args=ports, is_rank_zero=True,
                    skip_tokenizer_init=True, metrics_enabled=False, enable_scripted_runtime=False)
                channels.recv_from_tokenizer.setsockopt(zmq.RCVTIMEO, 10000)
                os.write(stdin_write, json.dumps(dict(rid="native-probe", input_ids=[1, 2],
                    max_new_tokens=samples, vocab_size=128, context_len=16)).encode() + b"\n")
                request = sock_recv(channels.recv_from_tokenizer)
                self.assertEqual(list(request.input_ids), [1, 2])
                self.assertIsNone(request.http_worker_ipc)
                self.assertEqual(request.sampling_params.max_new_tokens, samples)
                values = {field.name: None for field in msgspec.structs.fields(BatchTokenIDOutput)
                          if field.required}
                values.update(rids=[request.rid], finished_reasons=[{"type": "length", "length": samples}],
                    decoded_texts=[""], decode_ids=[array("i")], read_offsets=[0], output_ids=[array("i", [3] if samples else [])],
                    skip_special_tokens=[True], spaces_between_special_tokens=[True], no_stop_trim=[False],
                    prompt_tokens=[2], reasoning_tokens=[0], completion_tokens=[samples], cached_tokens=[0])
                channels.send_to_detokenizer.send_output(BatchTokenIDOutput(**values))
                output, completed = read_frame(stdout_read), read_frame(stdout_read)
                self.assertEqual((output["event"], output["rid"], output["terminal"]),
                                 ("output", "native-probe", True))
                self.assertEqual(completed, dict(event="completed", rid="native-probe", error=None))
                os.close(stdin_write)
                stdin_write = -1
                ledger[0].join(timeout=10)
                self.assertEqual(ledger[0].exitcode, 0)
            finally:
                for fd in (stdin_read, stdin_write, stdout_read, stdout_write):
                    if fd >= 0:
                        os.close(fd)
                if channels is not None:
                    context = channels.recv_from_tokenizer.context
                    for socket in (channels.recv_from_tokenizer, channels.recv_from_rpc,
                                   channels.send_to_tokenizer.socket, channels.send_to_detokenizer.socket):
                        socket.close(linger=0)
                    context.term()
                for process in ledger:
                    if process.is_alive():
                        process.terminate()
                    process.join(timeout=10)


if __name__ == "__main__":
    unittest.main()
