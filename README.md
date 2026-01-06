## 環境構築

```
uv sync --locked
```


## 実行方法

### データ収集

```
uv run python src/collect_oai.py
```

**年ごとの数集計**
```sql
SELECT substr(createdAt, 1, 4) as year, count(*) FROM arxiv_oai_metadata group by year;
```

### トークン数の予測

```
uv run python src/estimate_tokens.py
```

text-embedding-3-small 1M tokensあたり $0.02

https://platform.openai.com/docs/pricing#embeddings

## 静的解析

チェック

```
uv run ruff check .
```

自動修正

```
uv run ruff check . --fix
```

## 型チェック

```
uv run pyrefly check .
```