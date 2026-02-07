import json
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
import openai_controller as sut


def _make_embedding_resp(embeddings_in_output_order):
    """
    embeddings_in_output_order: list[tuple[index:int, embedding:list[float]]]
    OpenAI SDK の embeddings.create() の戻り値っぽい形を作る
    """
    data = []
    for idx, emb in embeddings_in_output_order:
        data.append(SimpleNamespace(index=idx, embedding=emb))
    return SimpleNamespace(data=data)


@pytest.fixture
def controller(monkeypatch):
    """
    OpenAiController.__init__ 内で OpenAI() が呼ばれるので、そこをモックして差し替える。
    """
    mock_client = MagicMock()
    monkeypatch.setattr(sut, "OpenAI", lambda: mock_client)

    c = sut.OpenAiController()
    c.poll_interval_seconds = 0.0
    c.max_inputs_per_batch = 3
    return c


class TestOpenAiController:
    def test_get_embeddings_raises_value_error_when_inputs_less_than_max(self, controller):
        """
        get_embeddingsのinputsが特定のサイズを超過した場合はエラーとする
        """
        controller.max_inputs_per_batch = 2
        with pytest.raises(ValueError, match="inputs size error"):
            controller.get_embeddings(["a", "b", "c"])

    def test_get_embeddings_sorts_by_index(self, controller):
        """
        get_embeddingsが正常終了時の結果の順番はinputsの順に依存すること
        """
        controller.max_inputs_per_batch = 2  # len(inputs)=2 ならOK

        # わざと index の順序を入れ替えて返す
        resp = _make_embedding_resp([
            (1, [0.2, 0.3]),
            (0, [0.0, 0.1]),
        ])
        controller.client.embeddings.create.return_value = resp

        out = controller.get_embeddings(["t0", "t1"])
        assert out == [[0.0, 0.1], [0.2, 0.3]]
        controller.client.embeddings.create.assert_called_once()

    def test_get_embeddings_retries_then_success(self, controller, monkeypatch):
        """
        get_embeddingsがリトライを行うことを確認する
        """
        controller.max_inputs_per_batch = 1

        # sleep / jitter を潰してテストを安定化
        monkeypatch.setattr(sut.time, "sleep", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(sut.random, "random", lambda: 0.0)

        controller.client.embeddings.create.side_effect = [
            Exception("transient"),
            Exception("transient"),
            Exception("transient"),
            _make_embedding_resp([(0, [1.0, 2.0])]),
        ]

        out = controller.get_embeddings(["x"], max_retries=3, base_sleep=0.001)
        assert out == [[1.0, 2.0]]
        assert controller.client.embeddings.create.call_count == 4

    def test_get_embeddings_retries_then_failed(self, controller, monkeypatch):
        """
        get_embeddingsがリトライしても失敗するケース
        """
        controller.max_inputs_per_batch = 1

        # sleep / jitter を潰してテストを安定化
        monkeypatch.setattr(sut.time, "sleep", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(sut.random, "random", lambda: 0.0)

        controller.client.embeddings.create.side_effect = [
            Exception("transient"),
            Exception("transient"),
            Exception("transient"),
        ]
        with pytest.raises(Exception):
            controller.get_embeddings(["x"], max_retries=3, base_sleep=0.001)
        assert controller.client.embeddings.create.call_count == 4

    def test_get_embeddings_rate_limit_error_is_raised_immediately(self, controller, monkeypatch):
        """
        get_embeddingsでRateLimitErrorが発生した場合は即時終了とする
        """
        controller.max_inputs_per_batch = 1

        class DummyRateLimitError(Exception):
            pass

        # openai_controller モジュール内で参照される RateLimitError を差し替え
        monkeypatch.setattr(sut, "RateLimitError", DummyRateLimitError)

        controller.client.embeddings.create.side_effect = DummyRateLimitError("rate limited")

        controller.client.embeddings.create.side_effect = sut.RateLimitError("rate limited")

        with pytest.raises(sut.RateLimitError):
            controller.get_embeddings(["x"], max_retries=5)

        assert controller.client.embeddings.create.call_count == 1

    def test_request_embeddings_batch_splits_and_calls_api(self, controller, tmp_path):
        controller.max_inputs_per_batch = 3

        inputs = [
            sut.EmbeddingInput(id=f"id{i}", text=f"hello {i}")
            for i in range(7)
        ]

        def fake_files_create(*, file, purpose):
            assert purpose == "batch"
            return SimpleNamespace(id=f"file_{fake_files_create.counter}")

        fake_files_create.counter = 0

        def files_create_wrapper(*args, **kwargs):
            res = fake_files_create(*args, **kwargs)
            fake_files_create.counter += 1
            return res

        controller.client.files.create.side_effect = files_create_wrapper

        def fake_batches_create(*, input_file_id, endpoint, completion_window):
            assert endpoint == "/v1/embeddings"
            assert completion_window == "24h"
            return SimpleNamespace(id=f"batch_for_{input_file_id}")

        controller.client.batches.create.side_effect = fake_batches_create

        workdir = tmp_path / "work"
        reqs = controller.request_embeddings_batch(inputs, workdir=str(workdir))

        assert len(reqs) == 3
        assert controller.client.files.create.call_count == 3
        assert controller.client.batches.create.call_count == 3

        jsonl_files = sorted(workdir.glob("emb_*.jsonl"))
        assert len(jsonl_files) == 3

        first = jsonl_files[0].read_text(encoding="utf-8").splitlines()
        obj0 = json.loads(first[0])
        assert obj0["method"] == "POST"
        assert obj0["url"] == "/v1/embeddings"
        assert obj0["body"]["model"] == "text-embedding-3-small"

    def test_request_embeddings_batch_splits_and_calls_api_with_tmp_path(self, controller):
        controller.max_inputs_per_batch = 3

        inputs = [
            sut.EmbeddingInput(id=f"id{i}", text=f"hello {i}")
            for i in range(7)
        ]

        def fake_files_create(*, file, purpose):
            assert purpose == "batch"
            return SimpleNamespace(id=f"file_{fake_files_create.counter}")

        fake_files_create.counter = 0

        def files_create_wrapper(*args, **kwargs):
            res = fake_files_create(*args, **kwargs)
            fake_files_create.counter += 1
            return res

        controller.client.files.create.side_effect = files_create_wrapper

        def fake_batches_create(*, input_file_id, endpoint, completion_window):
            assert endpoint == "/v1/embeddings"
            assert completion_window == "24h"
            return SimpleNamespace(id=f"batch_for_{input_file_id}")

        controller.client.batches.create.side_effect = fake_batches_create

        reqs = controller.request_embeddings_batch(inputs, workdir=None)

        assert len(reqs) == 3
        assert controller.client.files.create.call_count == 3
        assert controller.client.batches.create.call_count == 3


    def test_wait_embeddings_batch_parses_results_and_deletes_files(self, controller, monkeypatch):
        controller.poll_interval_seconds = 0.0

        def fake_poll(batch_id):
            return SimpleNamespace(status="completed", output_file_id=f"out_{batch_id}")

        monkeypatch.setattr(controller, "_poll_batch", fake_poll)

        out_lines = [
            json.dumps({
                "custom_id": "id0",
                "response": {"body": {"data": [{"embedding": [0.0, 0.1]}]}}
            }),
            json.dumps({
                "custom_id": "id1",
                "response": {"body": {"data": [{"embedding": [0.2, 0.3]}]}}
            }),
            json.dumps({
                "custom_id": "id_bad",
                "response": {"body": {"data": [{"embedding": "not-a-list"}]}}
            }),
            json.dumps({
                "response": {"body": {"data": [{"embedding": [9.9]}]}}
            }),
        ]
        raw = ("\n".join(out_lines) + "\n").encode("utf-8")

        controller.client.files.content.return_value.read.return_value = raw

        batch_requests = [
            sut.EmbeddingBatchRequest(batch_id="b0", file_id="in0"),
            sut.EmbeddingBatchRequest(batch_id="b1", file_id="in1"),
        ]

        results = list(controller.wait_embeddings_batch(batch_requests))

        assert [(r.id, r.embedding) for r in results] == [
            ("id0", [0.0, 0.1]),
            ("id1", [0.2, 0.3]),
            ("id0", [0.0, 0.1]),
            ("id1", [0.2, 0.3]),
        ]

        assert controller.client.files.delete.call_count == 4
        controller.client.files.delete.assert_any_call("in0")
        controller.client.files.delete.assert_any_call("out_b0")
        controller.client.files.delete.assert_any_call("in1")
        controller.client.files.delete.assert_any_call("out_b1")

    def test_wait_embeddings_batch_raises_if_not_completed(self, controller, monkeypatch):
        def fake_poll(_batch_id):
            return SimpleNamespace(status="failed", output_file_id=None)

        monkeypatch.setattr(controller, "_poll_batch", fake_poll)

        with pytest.raises(RuntimeError, match="Batch not completed"):
            list(controller.wait_embeddings_batch([
                sut.EmbeddingBatchRequest(batch_id="b0", file_id="in0")
            ]))

    def test_wait_embeddings_batch_raises_if_output_file_missing(self, controller, monkeypatch):
        def fake_poll(_batch_id):
            return SimpleNamespace(status="completed")  # output_file_id 無し

        monkeypatch.setattr(controller, "_poll_batch", fake_poll)

        with pytest.raises(RuntimeError, match="output_file_id is missing"):
            list(controller.wait_embeddings_batch([
                sut.EmbeddingBatchRequest(batch_id="b0", file_id="in0")
            ]))
