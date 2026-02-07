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



### OpenAI Embeddingの作成

```
uv run python src/openai_embedding.py
```

### FAISSによる検索

```
uv run python src/search_faiss.py
0.5959165692329407 oai:arXiv.org:2501.17739 Testing Research Software: An In-Depth Survey of Practices, Methods, and Tools
0.5603157877922058 oai:arXiv.org:2505.22884 Evolution analysis of software quality metrics in an open-source java project: A case study on TestNG
0.5455959439277649 oai:arXiv.org:2505.17168 Designing and Implementing Robust Test Automation Frameworks using Cucumber BDD and Java
0.5449530482292175 oai:arXiv.org:2504.11053 QualiTagger: Automating software quality detection in issue trackers
0.5306346416473389 oai:arXiv.org:2504.20357 Automated Unit Test Case Generation: A Systematic Literature Review
```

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
uv run pyrefly check ./src
```

## 自動テスト

```
uv run pytest tests
```

```
uv run pytest --cov=src --cov-report=term-missing
```