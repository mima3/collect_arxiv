from openai import OpenAI, RateLimitError
import random
import time
from typing import List, Optional, Iterator, Literal
import json
import os
import tempfile
from item import EmbeddingInput, EmbeddingBatchRequest, EmbeddingBatchResult



class OpenAiController:
    def __init__(self):
        # 環境変数OPENAI_API_KEYが必要
        self.client = OpenAI()
        self.poll_interval_seconds: float = 10.0
        # embeddings batch の制限(最大 50,000 inputs)に合わせる用途
        self.max_inputs_per_batch: int = 50_000


    def get_embeddings(
        self,
        inputs: List[str],
        *,
        model: str = "text-embedding-3-small",
        max_retries: int = 3,
        base_sleep: float = 0.5,
    ) -> list[list[float]]:
        """
        Embeddings API をリトライ付きで呼ぶ。
        - 429 / 5xx / 一時的ネットワークエラーを想定して指数バックオフ。
        - 永続的エラー（不正な入力など）は即失敗させる。
        """
        last_err: Exception | None = None
        if self.max_inputs_per_batch < len(inputs):
            raise ValueError("inputs size error.")

        for attempt in range(max_retries + 1):
            try:
                resp = self.client.embeddings.create(model=model, input=inputs)
                # 念のため data の順序を入力順に整列（多くの場合そのままだが保険）
                data_sorted = sorted(resp.data, key=lambda d: d.index)
                return [d.embedding for d in data_sorted]
            except RateLimitError as e:
                # 制限エラーは即時
                raise e
            except Exception as e:
                last_err = e

                # ここでは例外型を細かく分岐しない（SDKの例外体系が変わる可能性があるため）
                # 代わりに「最後の数回は諦める」「待って再試行」という運用上安全な方針にする。
                if attempt >= max_retries:
                    raise last_err

                # 指数バックオフ + ジッター
                sleep = base_sleep * (2**attempt)
                sleep *= 1.0 + random.random() * 0.2  # 0〜20%ジッター
                time.sleep(sleep)

    def request_embeddings_batch(
        self,
        inputs: List[EmbeddingInput],
        *,
        model: str = "text-embedding-3-small",
        completion_window: Literal["24h"] = "24h",
        # JSONLを複数に分割したい場合に使う（Noneなら一時ファイルのみ）
        workdir: Optional[str] = None,
    ) -> list[EmbeddingBatchRequest]:
        chunks = self._chunked(inputs, self.max_inputs_per_batch)
        batch_jobs = []
        # workdir が無ければテンポラリディレクトリ
        if workdir is None:
            tmp_ctx = tempfile.TemporaryDirectory()
            workdir_path = tmp_ctx.name
        else:
            os.makedirs(workdir, exist_ok=True)
            tmp_ctx = None
            workdir_path = workdir
        try:
            for chunk in chunks:
                jsonl_path = os.path.join(workdir_path, f"emb_{chunk[0].id}.jsonl")
                self._write_embeddings_jsonl(jsonl_path, chunk, model)
                # upload (purpose="batch")
                with open(jsonl_path, "rb") as f:
                    in_file = self.client.files.create(file=f, purpose="batch")
                # batch create
                # https://platform.openai.com/docs/api-reference/batch/create
                batch = self.client.batches.create(
                    input_file_id=in_file.id,
                    endpoint="/v1/embeddings",
                    completion_window=completion_window,
                )
                batch_jobs.append(EmbeddingBatchRequest(batch_id=batch.id, file_id=in_file.id))
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()
        return batch_jobs
    
    def wait_embeddings_batch(self, batch_requests: list[EmbeddingBatchRequest]) -> Iterator[EmbeddingBatchResult]:
        # 単純ループで待機しているが全てが終了するまでの待機なので、よしとする
        for batch_request in batch_requests:
            batch = self._poll_batch(batch_request.batch_id)
            if batch.status != "completed":
                # 失敗したバッチ：error_file_id があれば回収可能
                raise RuntimeError(f"Batch not completed: id={batch_request.batch_id} status={batch.status}")
            if not getattr(batch, "output_file_id", None):
                raise RuntimeError(f"Batch completed but output_file_id is missing: id={batch_request.batch_id}")
            raw = self.client.files.content(batch.output_file_id).read()
            for line in raw.decode("utf-8").splitlines():
                obj = json.loads(line)
                custom_id = obj.get("custom_id")
                if not custom_id:
                    continue
                # response.body.data[0].embedding を取り出す
                resp = obj.get("response", {})
                body = resp.get("body", {})
                data = body.get("data", [])
                if not data:
                    continue
                emb = data[0].get("embedding")
                if not isinstance(emb, list):
                    continue
                yield EmbeddingBatchResult(
                    id=custom_id,
                    embedding=emb
                )
            # 終了処理
            self.client.files.delete(batch_request.file_id)
            self.client.files.delete(batch.output_file_id)



    def _chunked(self, lst: list[EmbeddingInput], size: int = 100) -> list[list[EmbeddingInput]]:
        return [lst[i:i + size] for i in range(0, len(lst), size)]

    def _write_embeddings_jsonl(
        self,
        path: str,
        inputs: List[EmbeddingInput],
        model: str,
    ) -> None:
        """
        Batch input JSONL を作成する。
        custom_id に全体インデックスを埋め込む（後で入力順に復元するため）。
        """
        with open(path, "w", encoding="utf-8") as f:
            for input in inputs:
                line = {
                    "custom_id": f"{input.id}",
                    "method": "POST",
                    "url": "/v1/embeddings",
                    "body": {
                        "model": model,
                        "input": input.text,
                    },
                }
                f.write(json.dumps(line, ensure_ascii=False) + "\n")

    def _poll_batch(self, batch_id: str):
        """
        Batch の完了待ち。
        """
        terminal = {"completed", "failed", "expired", "cancelled"}
        while True:
            b = self.client.batches.retrieve(batch_id)
            if b.status in terminal:
                return b
            time.sleep(self.poll_interval_seconds)
