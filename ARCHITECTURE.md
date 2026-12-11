# ARCHITECTURE.md — BRIM

- 対応設計書: `docs/BRIM_RNA_ATAC_Integration_Design_v2.md`（版2.0）
- 最終更新: 2026-09-06

このファイルは境界と責務を定義する。仕様の詳細は設計書を参照する。

---

## 1. レイヤ境界

```
┌─────────────────────────────────────────────┐
│ Bulk_RNAseq_Analyzer.py                     │  UI層
│  - Streamlit widget、タブ構成                │
│  - session state の読み書き                  │
│  - エラー表示、ダウンロードボタン             │
└───────────────┬─────────────────────────────┘
                │  DataFrame + 明示的な設定値
                ▼
┌─────────────────────────────────────────────┐
│ brim_enrichment.py     （既存）              │  解析層
│ brim_tf_networks.py    （既存）              │  Streamlit非依存
│ brim_atac.py           （Phase 1）           │
│ brim_multiomics.py     （Phase 3）           │
│ brim_tf_integration.py （Phase 5）           │
│ brim_atac_sets.py / brim_atac_diagnostics.py │
│ brim_bigwig.py        （ATAC拡張）           │
│ brim_provenance.py     （Phase 0.5）         │
└───────────────┬─────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────┐
│ references/            参照データ            │
│ sample_data/           サンプルデータ         │
└─────────────────────────────────────────────┘
```

### 境界の規則

**解析層は Streamlit に依存しない。** 次を行わない。

- `import streamlit`
- `st.session_state` の読み書き
- `st.error` / `st.warning` / `st.stop` の呼び出し
- ダウンロードUIの生成
- 暗黙の閾値取得（すべて引数で受ける）

解析関数は DataFrame と明示的な設定値を受け取り、DataFrame または型付き結果を返す。
検証上の問題は戻り値または例外として返し、表示はしない。

**UI層は計算を持たない。** イベントハンドラ内に直接計算を書かず、解析層の関数を呼ぶ。

---

## 2. ファイル構成

```text
brim-app/
├─ Bulk_RNAseq_Analyzer.py       # Streamlit UI、既存RNA機能
├─ i18n.py                       # 多言語（既存）
├─ brim_enrichment.py            # KEGG/GO/GSEA（既存）
├─ brim_tf_networks.py           # TF activity: CollecTRI/DoRothEA（既存）
├─ brim_atac.py                  # ATAC入力、検証、DAR推定、annotation
├─ brim_multiomics.py            # RNA–ATAC統合、分類、要約
├─ brim_tf_integration.py        # TF候補推定（Level 2）
├─ brim_atac_sets.py             # ATAC遺伝子セット検定（並べ替え、Streamlit非依存）
├─ brim_atac_diagnostics.py      # p値の分布の点検（Streamlit非依存）
├─ brim_bigwig.py                # 純Pythonのbigwig読み取りとlocusトラック（Streamlit非依存、追加依存なし）
├─ brim_motif_import.py          # 外部ツールのmotif結果の取り込み（Level 3、Phase 6）
├─ validation/nearest_gene_comparator.py # Phase 7 P7.1 検証専用・入出力なしのnearest比較
├─ validation/phase7_protocol.py   # Phase 7 P7.3 事前protocolのオフライン検証
├─ validation/phase7_execution_manifest.py # Phase 7 P7.4 宣言hashの照合
├─ brim_provenance.py            # manifest、checksum、環境情報
├─ references/
│  ├─ *.csv                      # 既存の自動走査対象（_EXTERNAL_REFS）
│  └─ genome_annotations/
│     ├─ hg38_genes.tsv.gz
│     ├─ mm10_genes.tsv.gz
│     └─ manifest.json
├─ sample_data/
│  ├─ BRIM_ATAC_peak_counts.csv
│  ├─ BRIM_ATAC_metadata.csv
│  └─ BRIM_ATAC_DAR.csv
├─ scripts/
│  ├─ build_gene_annotations.py
│  ├─ benchmark_atac_mapping.py
│  └─ run_phase7_nearest_comparison.py # 検証専用CLI、完了markerとhash付きローカル出力
├─ tests/
│  ├─ test_atac.py
│  └─ test_provenance.py
└─ docs/
   ├─ validation_report.md
   └─ motif_analysis_guide.md
```

初期実装では package 化しない。安定後に `brim_core/` へ移行できるよう、
各モジュールの公開関数を限定する。

`validation/phase7_protocol.py`は標準ライブラリのみの検証専用モジュールであり、
Streamlit、ネットワーク、filesystem、CLI、production moduleを使わない。事前protocolを
検証・canonical化するが、論文・権利情報の真実性を判断しない。`docs/phase7_case_protocol_template.json`は
未記入の説明用templateであり、有効な実行資産ではない。後続の検証用ツールは検証済みprotocolを
消費し、通常app・通常ZIP・RNA-only・core解析には接続しない。

`validation/phase7_execution_manifest.py`はP7.3 validatorと標準ライブラリだけを使う
検証専用モジュールで、宣言されたID/hashの対応を確認する。実ファイルの存在・内容や
hashは確認せず、filesystem、network、CLI、Streamlit、production、通常ZIPに接続しない。

**参照データの2系統は意図的に分離する。**
既存の `references/*.csv` は glob で自動走査され `_EXTERNAL_REFS` に読み込まれる。
genome annotation はサイズと構造が異なるため `references/genome_annotations/` に
gzip圧縮TSV + manifest で配置し、既存の走査対象に含めない。統合しないことが設計判断である。

---

## 3. モジュール責務と公開API

### 3.1 `brim_atac.py`（Phase 1）

ATAC-seq入力の読み込み、検証、DAR推定、peak–gene mapping。

```python
read_peak_count_matrix(file_obj, sep, coordinate_column_mode, coordinate_system) -> pd.DataFrame
parse_peak_coordinates(index_or_columns) -> pd.DataFrame
run_dar(counts_df, metadata, ref_condition, test_condition,
        normalization, n_cpus, padj_threshold, lfc_threshold,
        prefilter_enabled=False, prefilter_total_count=10,
        size_factors=None) -> pd.DataFrame
read_dar_table(file_obj, sep, padj_threshold, lfc_threshold,
               coordinate_system, column_map=None) -> pd.DataFrame
read_peak_gene_mapping(file_obj, sep, peaks, coordinate_system=None) -> pd.DataFrame
validate_dar_table(df, coordinate_system, padj_threshold,
                   lfc_threshold) -> ValidationResult
standardize_chromosomes(df, build) -> tuple[pd.DataFrame, TransformLog]
load_gene_annotation(build) -> pd.DataFrame
map_peaks_to_promoters(peaks, genes, upstream, downstream) -> pd.DataFrame
map_peaks_to_nearest_tss(peaks, genes, max_distance) -> pd.DataFrame
merge_peak_gene_evidence(*edge_tables) -> pd.DataFrame
summarize_atac_qc(peaks, edges, settings) -> dict
export_peaks_as_bed(dar_df, direction, thresholds) -> str
```

`run_dar` は既存の `run_deg` と同じく pydeseq2 を使う。行が遺伝子か peak かの
違いを除き処理は同一。正規化方式は引数で受け、既定を暗黙適用しない。

### 3.2 `brim_multiomics.py`（Phase 3）

RNA DEG結果とpeak–gene edgeの統合、分類、gene単位要約。

```python
standardize_rna_results(deg_results, gene_id_type) -> pd.DataFrame
check_integration_compatibility(rna_meta, atac_meta) -> CompatibilityResult
integrate_peak_gene_edges(rna, edges, thresholds) -> pd.DataFrame
classify_integration_edges(integrated, thresholds) -> pd.DataFrame
summarize_integration_by_gene(integrated, thresholds) -> pd.DataFrame
extract_gene_set(summary, integration_class) -> list[str]
build_integration_summary(edges, genes, settings) -> dict
```

`standardize_rna_results()` は、宣言された `gene_id` または `gene_symbol` を結合キーとして
保持する。symbol の大小文字変更・alias補完は行わず、Ensembl version suffixの除去だけを
明示transform logとともに許可する。両NA flagを含む統合データ契約と、
`CompatibilityResult` の `errors`、`warnings`、gene-ID対応件数・率は設計書§8・§10に従う。
解析層はメタデータや閾値をsession stateから読まない。

### 3.3 `brim_integration_enrichment.py`（Phase 4）

Level 1のclass別ローカルORAの入力集合・background・species別利用可否を定義する。
Streamlit、network access、session stateを持たず、実行は明示的なUI actionからだけ呼ばれる。

```python
build_ora_background(summary) -> list[str]
prepare_class_ora(summary, integration_class) -> tuple[list[str], list[str], list[str]]
run_class_ora(summary, integration_class, species, runner=run_overrepresentation) -> dict
```

backgroundはRNA検定済みで、少なくとも1本のATAC検定済みmapped peakを持つgene summaryに
限定し、`not_significant`を含む。未検定・unmapped・`rna_only_no_mapped_peak`は含めない。
Humanは同梱KEGG/GO-BPを、Mouseは同梱KEGGのみを利用する。Mouse GO-BPはhuman symbolの
同梱ライブラリを誤用しないため、未実行理由を結果とprovenanceに残す。

### 3.4 `brim_tf_integration.py`（Phase 5–6）

TF候補の推定と、外部motif結果の統合。

```python
# Phase 5（実装済み。Level 1の遺伝子summaryを入力とし、Streamlit・session_stateを使わない）
build_universe(summary) -> list[str]            # brim_integration_enrichment.build_ora_background と同一
describe_universe(summary) -> dict
resolve_gene_set(summary, set_name, universe) -> tuple[list[str], int]
build_target_sets(network, universe, min_targets) -> tuple[dict, dict]
benjamini_hochberg(pvalues) -> np.ndarray
test_target_enrichment(gene_set, universe, network, min_targets, network_source, set_name) -> pd.DataFrame
attach_tf_expression(tf_table, rna_results, thresholds) -> pd.DataFrame
attach_tf_activity(tf_table, activity_scores, sample_conditions, reference, test, source) -> pd.DataFrame
add_motif_placeholder(tf_table) -> pd.DataFrame  # motif軸は常に not_run
count_supported_axes(tf_table, alpha) -> pd.DataFrame  # 表示専用。統計量ではない（I-1.3）
compute_fingerprints(...) -> dict                # 古い結果の検出（I-6.2）
run_level2(...) -> dict
combine_tf_tables(runs) -> pd.DataFrame
get_tf_targets_in_set(tf_symbol, gene_set, network, edges) -> pd.DataFrame
build_tf_summary(runs, network_info) -> dict
# motif結果の取り込みは別モジュール brim_motif_import.py（Phase 6、下記3.4b）
```

### 3.4b `brim_motif_import.py`（Phase 6）

外部ツールのmotif結果の取り込み専用（BRIMはmotifをスキャンせず、外部ツールを実行せず、ネットワーク通信もしない）。
Streamlit・session_stateを使わず、閾値・genome build・種は引数で受け取る。

```python
build_peak_sets(dar, thresholds, genome_build, species) -> PeakSets      # opening / closing / 背景（検定済みの全peak）
build_homer_commands(peak_sets) -> list[str]                             # genome許可リスト（hg38, mm10）だけ。表示のみ
build_motif_bundle(peak_sets, app_version, generated_at) -> dict[str, str]   # MotifAnalysis/ のBEDとREADME
read_motif_results(data, file_name, tool, column_map) -> MotifTable      # HOMER knownResults.txt または汎用CSV/TSV
normalize_tf_symbols(motif_rows, reference_symbols) -> tuple[pd.DataFrame, dict]   # 未照合レポート付き
import_motif_result(table, peak_sets, peak_set, declaration, reference_symbols, imported_at) -> dict
attach_motif_enrichment(tf_table, imports, peak_sets, alpha, source_prepared) -> pd.DataFrame   # 表示用の結合ビュー
build_motif_summary(source, state, alpha) -> dict                        # manifestの tf_level3（表示用閾値を含む）
build_motif_export_files(bundle, source, state, tf_runs, alpha) -> dict[str, str]
```

`brim_tf_integration.py`（`fold_symbol`）に依存し、逆の依存はない。Level 3はLevel 2の現在の結果を要し、Level 2の結果・
`tf_candidates.csv`・`tf_level2`ブロック・`n_axes_*`は変更しない。UIは`Bulk_RNAseq_Analyzer.py`のIntegrationサブタブに置く。
アップロード処理は薄いハンドラで、中核は`import_uploaded_result`（単体テスト対象）。無効化: `invalidate_tf_level2_results`が
motif状態と`tf_level3`をインラインで消去し、`reset_motif_results`は描画時の古さ検出（peak集合のfingerprint不一致）専用。

Phase 5では、標的濃縮はCollecTRIのみ、背景はPhase 4のORA背景と同一、Fisherは片側、BH補正は選択した1つの
遺伝子集合内に限る。詳細な決定は`docs/phase5_implementation_plan.md`を参照する。

TF network の取得は既存 `brim_tf_networks.py` の
`load_collectri_network` を再利用する（`load_dorothea_network`は使用しない）。
TF activity の推定は既存 `infer_tf_activity` の結果を受け取るのみで、再計算しない。
UIは`Bulk_RNAseq_Analyzer.py`のIntegrationサブタブに置き、TF Activity実行時の条件は`tf_collectri_meta`に記録する。
Level 1再実行、または上流（RNA・ATAC・閾値・contrast・種・mapping・入力）の変更では、ORAとLevel 2の結果を
`reset_tf_integration_results()`で消去する。TF Activityの再推定だけの場合は、`invalidate_tf_level2_results()`で
Level 2の結果のみを消去する（ORAは保持）。

### 3.5 `brim_provenance.py`（Phase 0.5）

manifest生成。**RNA単独解析でもこのモジュールを経由する。**

```python
file_checksum(file_obj) -> str
collect_environment() -> dict
build_manifest(inputs, settings, counts, services) -> dict
render_manifest_markdown(manifest) -> str
describe_rna_data(raw_csv, results, metadata_frame) -> tuple[dict, dict]
describe_atac_data(input_record, results, peak_counts, edges, unmapped_peaks) -> tuple[dict, dict]
```

RNA用とATAC用で別々のmanifest生成経路を作らない。既存の
`reproducibility_report.json` はこの出力に置き換える。

### 3.5 例外

UIで解釈できる専用例外を定義する。英語の安定した error code と人向け詳細を持たせ、
多言語UI側で翻訳できるようにする。

```python
DARSchemaError
PeakCountMatrixError
CoordinateSystemError
GenomeBuildError
ReferenceAnnotationError
ContrastMismatchError
GeneIdentifierError
MotifImportError
InsufficientSampleError
```

---

## 4. データフロー

```text
RNA-seq raw count                  ATAC peak count matrix
    ↓ run_deg (既存)                   ↓ read_peak_count_matrix
deg_results                            ↓ run_dar
（padj_is_na を保持）                   │
    │                          または  │  read_dar_table
    │                                  ↓
    │                          標準DARテーブル（§8.1）
    │                                  ↓ map_peaks_to_*
    │                          peak–gene edges（§8.2）
    │                                  │
    └──────────────┬───────────────────┘
                   ↓ classify_integration_edges
        統合edgeテーブル（§8.3）／gene summary（§8.4）
                   ↓ class-specific local ORA              ← レベル1
                   ↓ test_target_enrichment 他
        TF候補テーブル（§8.5、motif列はNA）              ← レベル2
                   ↓ attach_motif_enrichment
        TF候補テーブル（motif列が埋まる）                 ← レベル3
```

**2つの入力モードは標準DARテーブルで合流する。** 下流は入力モードを意識しない。
モードの区別は `source_mode` 列とmanifestにのみ残る。

---

## 5. UI構成

```text
Upload | DEG | Multi-omics | Visualization | Network | Meta | Export | Info
```

`Multi-omics` タブ内はサブタブ。

```text
Multi-omics
  ├ ATAC-seq          （常時表示）
  └ Integration       （ATAC結果とRNA DEG結果が揃った場合のみ表示）
```

`Integration` サブタブは段階開示。レベル1の結果を表示した後に、レベル2の追加ボタンが
現れる。レベル2の後にレベル3。先頭で3択を提示しない。

段階開示により、レベルの状態は各 session state キーが None かどうかの2値になる。
レベル間遷移という概念を持たない。

---

## 6. Session state

### 6.1 追加キー

```text
atac_input_mode              # count_matrix / dar_table
atac_counts_df
atac_metadata
atac_normalization
atac_input_df
atac_validated_df
atac_validation_report
atac_genome_build
atac_species
atac_contrast
atac_mapping_settings
atac_peak_gene_edges
atac_unmapped_peaks
atac_results
integration_edge_results
integration_gene_results
integration_settings
integration_summary
integration_enrichment
integration_tf_results          # レベル2
integration_motif_results       # レベル3
integration_motif_source
integration_provenance
```

### 6.2 リセット関数

既存の `reset_data_results()` と `_DATA_RESULT_DEFAULTS` にATAC状態を混在させない。
別の辞書と関数を追加する。

```python
reset_atac_results()
reset_integration_results()
reset_peak_mapping_results()
reset_tf_integration_results()
```

### 6.3 Invalidation規則

| 変更 | クリアする結果 |
|---|---|
| ATAC入力モード変更 | ATAC全体、Integration全体、TF、motif |
| ATACファイル変更 | ATAC annotation以降、Integration全体、TF、motif |
| 正規化方式変更 | DAR推定以降すべて |
| genome build変更 | ATAC annotation以降、Integration全体、TF、motif |
| promoter window変更 | peak–gene edge以降、Integration全体、TF、motif |
| ATAC閾値変更 | ATAC分類、Integration分類、enrichment、TF、motif |
| RNA DEG再実行 | Integration全体、TF、motif |
| RNA閾値変更 | Integration分類、enrichment、TF、motif |
| contrast方向変更 | Integration全体、TF、motif |
| species変更 | ATACとIntegration全体、TF、motif |

レベル2・3の結果は常に上流の変更で破棄する。上流が変わったまま古いTF結果が残る
状態を許さない。

RNAデータ差し替え時は `reset_integration_results()` と
`reset_tf_integration_results()` を呼ぶが、独立して読み込まれたATAC原表は保持可能。
ただし species / contrast 不一致時は Integration を無効化する。

---

## 7. 外部通信

ユーザーデータを送る通信として許可されているのは既存の2つのみ。ブラウザのフォント取得（Google Fonts）とPNG出力時のMathJax取得はユーザーデータを含まず、READMEに記載している。

| 関数 | 送信先 | 送信内容 |
|---|---|---|
| `run_online_mapping()` | mygene.info | gene ID |
| `get_string_network_img()` | string-db.org | 遺伝子リスト |

いずれもユーザーの明示操作の後にのみ実行し、送信先と内容種別を事前表示する。
manifest に `external_services_used` として記録する。

**ATAC・統合機能は外部通信を追加しない。**

---

## 8. 依存関係

### 8.1 既存を再利用する

- pydeseq2 — RNA DEG および ATAC DAR
- scipy — Fisher正確検定
- statsmodels — BH補正
- pandas / numpy — データ操作、interval join
- plotly / matplotlib / seaborn — 可視化
- streamlit — UI層のみ

新規の統計エンジンを実装しない。DAR推定はRNAと同じ pydeseq2 を使う。

### 8.2 interval joinの採用判断と追加候補

比較検討の結果、Phase 1のinterval joinはpandas/NumPyによる自前実装を採用する。
対象操作がpromoter overlapとchromosome別nearest TSSに限定され、既存依存で実装・検証でき、
Windows portable配布に新たな依存を持ち込まないためである。公開関数の入出力契約から
内部実装を分離し、`bioframe`へ差し替え可能な構造を保つ。

`bioframe`への差し替えは、代表的な20万peak規模の入力で性能またはメモリ使用量が
実用要件を満たさないことを計測で確認した場合、または自前実装では安全に維持できない
interval semanticsが必要になった場合にだけ再検討する。採用時はWindows portableでの比較、
既存edgeとの同値性、tieと一対多edgeの保持を検証し、依存追加を別コミットで記録する。

interval semanticsは0-based half-openとする。promoter windowはstrand-awareでTSSから
upstream/downstreamの両端を含む。nearest-TSS距離はTSSがpeak内なら0、外ならpeakの
最寄り塩基までの距離とし、最小距離が同じ全遺伝子を保持する。

追加候補として残るもの:

- `bioframe` — 上記条件を満たした場合のinterval操作実装候補。現時点では追加しない。
- `pyarrow` — 将来Parquetへ移行する場合の候補。現時点では追加しない。

### 8.3 追加してはいけないもの

Windows portable 配布を壊す依存。具体的には、ゲノムFASTA、BAMファイル、または
外部バイナリ（bedtools、HOMER、MEME、samtools）を必要とするもの。

---

## 9. 参照データの管理

`references/genome_annotations/` 以下のファイルには manifest.json で次を付与する。

- source
- release
- download URL
- license / terms
- build
- SHA-256 checksum
- generation script

BRIM本体には完全なGTFではなく、必要列に限定したgzip圧縮TSVのgene/TSS tableを同梱する。
Parquetは追加エンジンを必要とするため、Windows portable互換性を優先してPhase 1では採用しない。
読み込みは`load_gene_annotation()`に隠蔽し、将来保存形式を変更しても利用側APIを変えない。

対応build: hg38 / GRCh38、mm10 / GRCm38。
将来候補: hg19 / GRCh37、mm39 / GRCm39。

参照annotationは再現性のため、次のGENCODE releaseに固定する。

| species | build | source / release | source page |
|---|---|---|---|
| Human | GRCh38 / hg38 | GENCODE Release 48 | `https://www.gencodegenes.org/human/release_48.html` |
| Mouse | GRCm38 / mm10 | GENCODE Release M25 | `https://www.gencodegenes.org/mouse/release_M25.html` |

実装時点の最新版へ自動追従しない。releaseを上げる場合は再現性に影響する意図的な判断として、
参照データと`references/genome_annotations/manifest.json`を別コミットで更新し、
CHANGELOGへ記録する。同manifestには各生成物についてsource、release、download URL、
license / terms、build、生成物のSHA-256 checksum、生成スクリプトとその呼び出し条件を記録する。

---

## 10. 変更時の手続き

このファイルの内容を変更する場合は、次を行う。

1. 変更を実装前に報告する（AGENTS.md「Do not make broad architectural changes
   without reporting them first」）
2. 設計書の該当章との整合を確認する
3. このファイルと設計書の両方を更新する

境界（§1）と禁止事項（§8.3）の変更は、設計書§21の差別化の主張に直接影響するため、
特に慎重に扱う。
