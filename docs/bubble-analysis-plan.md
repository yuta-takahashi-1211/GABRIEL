# GABRIELを用いた年次経済報告バブル認識分析プラン

## Context

年次経済報告（経済白書）**1980〜2000年の20年分**（各約30MB、計約600MB）を用いて、日本政府がバブルの発生・膨張・崩壊をどのように認識し、その認識がどう変遷したかを分析する。GABRIELライブラリを使い、非構造化テキストから構造化データを抽出する。

**対象期間の意義**: 第二次オイルショック後の安定成長期（1980〜85年）→ プラザ合意・円高不況と金融緩和（1985〜87年）→ バブル膨張期（1987〜89年）→ バブル崩壊（1990〜92年）→ 失われた10年（1993〜2000年）をカバーし、政府の認識がどの時点でどう転換したかを追跡できる。

**重要な前提**: GABRIELはOpenAI APIベースのライブラリである（Claude/Anthropic APIではない）。`OPENAI_API_KEY`が必要。

---

## 1. 前処理（API費用なし）

GABRIELにはPDFの自動チャンキング機能がないため、前処理が必要。

### 問題点
- 30MB PDFはOpenAI APIのファイルサイズ制限を超える可能性が高い
- 300ページ超のPDFは1回のAPI呼び出しのコンテキストウィンドウに収まらない
- GABRIELのPDF処理（`src/gabriel/utils/media_utils.py`）はbase64エンコードで全体を送信するため、大きなPDFには不向き

### 解決策
```python
import pypdf
import pandas as pd

# 各PDFからテキスト抽出 → 章単位で分割
for year, pdf_path in reports.items():
    reader = pypdf.PdfReader(pdf_path)
    chapters = split_by_chapter(reader)  # 目次・見出しベースで分割
    for ch_idx, chapter_text in enumerate(chapters):
        rows.append({"year": year, "chapter": ch_idx, "text": chapter_text})

df = pd.DataFrame(rows)
```

- 各年報告 → 10〜20チャプターに分割
- 各チャンク: 20,000〜50,000トークン（コンテキストウィンドウ内に収まる）
- 合計チャンク数: 約200〜400個

---

## 2. 分析パイプライン（5段階）

### Stage 1: `gabriel.extract` — 重要記述の構造化抽出

各チャンクから、バブルに関連する記述を構造化抽出する。

```python
results = await gabriel.extract(
    df,
    column_name="text",
    attributes={
        "economic_assessment": "景気・経済状況に関する政府の総合的な判断",
        "asset_price_mention": "地価・株価・資産価格に関する言及と評価",
        "risk_factors": "経済リスク・過熱リスクに関する警告や懸念",
        "policy_recommendation": "金融・財政政策に関する提言・方針",
        "bubble_terminology": "バブル・過熱・投機などの用語の使用とニュアンス",
    },
    model="gpt-5-mini",
    save_dir="./results/stage1_extract",
)
```

### Stage 2: `gabriel.rate` — バブル認識度スコアリング

抽出した記述を複数の軸で0〜100スコアリング。

```python
results = await gabriel.rate(
    extracted_df,
    column_name="extracted_text",
    attributes={
        "bubble_awareness": "資産価格バブルの存在を認識している度合い（0=完全に無視、100=明確に認識）",
        "risk_urgency": "経済リスクに対する危機感の度合い（0=楽観的、100=極めて深刻な警告）",
        "policy_responsiveness": "政策対応の必要性に関する認識（0=現状維持、100=即座の大幅な政策変更を主張）",
        "retrospective_critique": "過去の政策判断に対する自己批判の度合い（0=言及なし、100=明確な反省と分析）",
    },
    model="gpt-5-mini",
    save_dir="./results/stage2_rate",
)
```

### Stage 3: `gabriel.classify` — 政府スタンスの分類

各年の報告をカテゴリに分類。

```python
results = await gabriel.classify(
    yearly_summary_df,
    column_name="yearly_text",
    attributes={
        "government_stance": "バブル・経済過熱に対する政府の基本姿勢",
    },
    model="gpt-5-mini",
    save_dir="./results/stage3_classify",
)
# 期待されるラベル例: "楽観的成長論", "慎重な楽観", "リスク認知",
#   "危機対応", "バブル崩壊認定", "事後的反省"
```

### Stage 4: `gabriel.compare` — 年次間の論調変化分析

隣接する年の報告を比較し、論調の変化を検出。

```python
# DataFrameに前年と当年のテキストを並べる
results = await gabriel.compare(
    paired_df,
    column_name="current_year_text",
    comparison_column_name="previous_year_text",
    additional_instructions="経済認識・バブルに関する記述の変化に焦点を当て、"
        "どの表現が追加・削除・修正されたかを具体的に指摘すること",
    model="gpt-5-mini",
    save_dir="./results/stage4_compare",
)
```

### Stage 5: `gabriel.discover` — バブル前後の弁別的特徴発見

バブル前期・後期を分けるラベルを付与し、弁別的特徴を自動発見。

```python
# 1980-2000年を3期に分割してラベル付与
# "pre_bubble" (1980-1986): 安定成長〜プラザ合意
# "bubble" (1987-1991): バブル膨張〜崩壊初期
# "post_bubble" (1992-2000): 崩壊後〜失われた10年
results = await gabriel.discover(
    labeled_df,
    column_name="text",
    label_column_name="period",  # "pre_bubble" vs "bubble" vs "post_bubble"
    model="gpt-5-mini",
    save_dir="./results/stage5_discover",
)
```

---

## 3. API費用見積もり

### トークン数推定

| 項目 | 値 |
|---|---|
| 報告数 | 20年分 |
| 平均ページ数/年 | 約300ページ |
| 日本語テキストのトークン効率 | 約1,500〜2,500トークン/ページ |
| 1報告あたりトークン数 | 約450K〜750Kトークン |
| **総テキストトークン数** | **約9M〜15Mトークン** |

### 各ステージの費用（gpt-5-mini: $0.25/1M入力、$2.00/1M出力）

| ステージ | 入力トークン | 出力トークン | 費用 |
|---|---|---|---|
| Stage 1: Extract | 〜12M | 〜800K | $4.60 |
| Stage 2: Rate | 〜4M | 〜200K | $1.40 |
| Stage 3: Classify | 〜2M | 〜50K | $0.60 |
| Stage 4: Compare | 〜2M | 〜100K | $0.70 |
| Stage 5: Discover | 〜5M | 〜500K | $2.25 |
| **合計** | **〜25M** | **〜1.65M** | **約$9.55** |

### モデル別の総費用比較

| モデル | 入力単価(/1M) | 出力単価(/1M) | 推定総費用 | バッチモード |
|---|---|---|---|---|
| **gpt-5-nano** | $0.05 | $0.40 | **$1.91** | $0.96 |
| **gpt-5-mini** (推奨) | $0.25 | $2.00 | **$9.55** | $4.78 |
| gpt-4.1-mini | $0.40 | $1.60 | **$12.64** | $6.32 |
| gpt-5 | $1.25 | $10.00 | **$47.75** | $23.88 |
| o3 | $2.00 | $8.00 | **$63.20** | $31.60 |

**推奨: gpt-5-mini + バッチモード（`use_batch=True`）で約$5**

バッチモードは24時間以内に結果が返る非同期処理で、50%割引が適用される（`src/gabriel/utils/openai_utils.py:3024`）。

---

## 4. 実行上の考慮事項

### OpenAI APIティア要件
- **Tier 1**以上を推奨（$5以上の支払い実績）
- Tier 1のレート制限で十分処理可能（バッチモード使用時は制約なし）

### 実行時間
- バッチモード: 最大24時間（通常数時間）
- リアルタイムモード: GABRIELの並列処理（デフォルト650並列、メディア時325並列）により高速処理可能
- チェックポイント機能（`reset_files=False`）により中断・再開が可能

### 日本語処理の注意点
- tiktokenは日本語テキストのトークン化効率が英語より低い（1文字 ≈ 1〜3トークン）
- `_approx_tokens()`関数（`openai_utils.py:442`）は英語基準（1.5 tokens/word）なので、日本語では正確でない可能性あり
- 実際の費用は見積もりの±30%程度の誤差を想定すべき

### 出力
- 各ステージの結果はCSV/Parquet形式で保存
- `responses/`ディレクトリに生のAPI応答が監査証跡として保存
- Discoverタスクは`discover_results_snapshot.json`と`discover_results_export.zip`を生成

---

## 5. 分析で得られる成果物

1. **年次バブル認識スコア推移グラフ** — 4軸（bubble_awareness, risk_urgency, policy_responsiveness, retrospective_critique）の20年間推移
2. **政府スタンス分類表** — 各年の政府姿勢の分類と移行パターン
3. **年次間論調変化レポート** — 19ペアの年次比較による認識転換点の特定
4. **バブル前後の弁別的特徴リスト** — 自動発見されたバブル前期・後期を区別する言語的・内容的特徴
5. **構造化抽出データセット** — 全チャンクから抽出された経済認識・資産価格・リスク・政策記述の構造化データ

---

## 6. 検証方法

1. ダミーモードでの動作確認: `use_dummy=True`でAPI費用なしにパイプライン全体を実行
2. 1年分のみでパイロット実行: 最小限のデータでエンドツーエンドを確認
3. 結果の目視検証: `gabriel.view()`で抽出結果をスポットチェック
4. スコアの妥当性確認: 既知の転換点（1985年プラザ合意、1989年金融引締め、1991年バブル崩壊）前後でスコアが転換しているか確認
