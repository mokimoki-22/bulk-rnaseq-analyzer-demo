# PLAN.md — BRIM v2.0 実装計画

- 対応設計書: `docs/BRIM_RNA_ATAC_Integration_Design_v2.md`（版2.0, 2026-09-04）
- 現在Phase: **Phase 7 実データ検証の事前確認**
- 最終更新: 2026-12-02

## Current development status

この節を、PCやCodexを切り替えて作業を再開するときの唯一の現在地とする。
実装前に`AGENTS.md`、この節、関連する`ARCHITECTURE.md`と設計書を確認すること。

- **2026-12-05 最新の現在地:** 以降にある旧Next taskや「未接続」はその時点の履歴。この記載が優先。Phase 7のID保持・M25参照の明示変換・partial比較は製品コードへ実装し、ローカルの指定テストとA/Bローカル限定GO、C判断を完了。新経路はmouse/single studyの明示選択のみで、参照・入力・条件・少数検体の警告を記録する。一般の0件mappingと通常RNAの極大countは未修正。
- **OPEN QUESTION（2026-12-05、Streamlit 1.39）:** 別フォルダにStreamlit 1.39とその依存を用意し、Single Study選択時に `st.button(..., width="stretch")` が未対応でTypeErrorとなることを確認。変更前commit `28690ce` のアプリcopyでも同条件で同じエラーを再現したため、今回のID変更に固有とは判断しない。依存は現行環境と異なる別セットであり全環境の証明ではない。要求version `>=1.39` と実挙動が不一致。今回のSingle Study・ID保持代表経路の幅指定と入れ子表示を修正し、1.39隔離環境で人工入力からDEG結果の画面表示まで確認。色設定の内側の折りたたみは廃止。Multi Study等には未修正のwidth指定が残り、全画面互換性は未確認。依存下限変更やテストskipは行っていない。
- **Next task（2026-12-05）:** Single StudyのStreamlit 1.39局所修正に対応するGitHub Actions 4環境の結果を確認し、A/B監査とC判断を経て次の作業を決める。全画面互換性や実データ検証の完了は主張しない。
- **Streamlit 1.39局所修正（C判断、2026-12-05）:** Single Study・ID保持代表経路の幅指定と色設定の入れ子を修正。1.39隔離環境で人工ID入力→DEG結果1件と標準サンプル1件、現行1.67環境で新テストとID画面suite計9件および標準サンプル1件が成功。health 200。A/Bローカル限定GO、新CI未確認。ほかの画面のwidth指定や全画面互換性・実データ精度は未確認。
- **CI・監査:** commit `bc76534` のGitHub Actions run `47578863671` はWindows/Ubuntu × Python 3.11/3.12の4環境で成功。A/BはID接続変更とCIに限定してGO。Phase 7完了・実データ採用・次Phase移行のGOではない。
- **検証:** 関連テスト307件成功（PyDESeq2警告13件）、画面suite 27件成功（警告1件）、追加変数の消去を加えた後の新画面8件成功（警告1件）、ローカルStreamlit health OK。人工参照と画像生成は該当画面試験でmock。監査A/Bはローカル範囲限定GO、全suiteの独立再実行ではない。

- **次PCでの再開手順（2026-10-02時点の履歴）:** 当時の共有commitは`60f7702`。別PCの既存cloneで
  `git status --short --branch`を確認し、未コミット変更がなければ`git pull --ff-only origin main`を実行する。
  `git log -1 --oneline`が`60f7702`以降であることを確認してから作業する。環境未作成の場合だけ
  `.venv`を作り`python -m pip install -r requirements.txt`を実行し、READMEの方法でアプリを起動する。
- **履歴（2026-10-02）:** commit `60f7702`で、同梱RNAサンプルの重複gene symbolがDEGで発生させる
  `cannot reindex on an axis with duplicate labels`を修正した。同名行のcountを既存規則で合算し、件数をUIとprovenanceに記録する。
  RNA 17件、ATAC 46件の関連テストが成功。Bulk RNAと同じ12サンプル・3群を持つ人工ATACデータを追加した。
- **マルチオミクスサンプルの手動操作:** UploadタブでRNAサンプルを読み込み、12サンプルを
  `Ctrl_1..4`→`Control`、`TrtA_1..4`→`Treatment_A`、`TrtB_1..4`→`Treatment_B`に割り当て、
  DEGは`Control`をreference、`Treatment_A`をtestとして実行する。Multi-omicsのATAC count matrixに
  `sample_data/BRIM_ATAC_bulk_matched_peak_counts.csv`を読み込み、同名サンプルを
  `sample_data/BRIM_ATAC_bulk_matched_metadata.csv`と同じ3群へ割り当て、同じcontrastでDARを実行する。
  peak–gene mapping入力には`sample_data/BRIM_ATAC_bulk_matched_peak_gene_mapping.csv`を使う。
  これらは機能確認用の人工データで、生物学的結論には使わない。
- **CI（2026-10-02時点の履歴）:** 当時`60f7702`のpush後のGitHub Actions 4環境は未確認だった。後の結果は下記CI確認を参照。
- **Phase 6で残っていた作業（2026-10-02時点）:** この実サンプルの手動UI経路確認に加え、motif結果ファイルの実アップロード経路と監査役A・Bの最終監査。
  これらが完了するまでPhase 6を完了扱いにせず、Phase 7を開始しない。

- **Current phase:** Phase 6完了。Phase 7の実データ検証・公開は未完了。GSE157359を候補として事前確認中で、正式採用・実データ解析は未実施。以前のGSE204736は未採用。
- **少数検体・ATAC数値安全:** 各群1・2検体を受け付け3以上を推奨し、1対1は分散推定ができないため停止する。ATAC count・座標・TSSの数値精度を検査し、危険な値は明示拒否する。Phase 7 v1の3検体基準を維持しv2に少数検体方針を記録する。関連テストと画面起動を確認した。大容量ファイルのメモリ使用量、実データへの適用、正式検証は未確認。
- **履歴: 以前のNext task（2026-12-02）:** GSE157359のRNA/ATACの同一動物対応、QC、ID版番号と明示変換契約、座標、原著との差、利用・再配布条件を確認する。A/B監査とC判断を経てプロトコルを固定し、未解決のまま実データ解析を開始しない。一部の過去調査資料は共有されていないため、別PCでは資料と根拠を再確認する。
- **P7.1入力契約（C判断）:** gene_symbolではgene ID単位の比較が曖昧なため、標準化済みのunique canonical gene_idのみを受理し暗黙変換しない。full edgeの`multiple`はpromoter+nearestの整合する証拠のみ許容する。具体的な拒否条件と追加テストはPhase 7計画§3に記録。
- **P7.1 RNA欠落（C判断）:** RNA結果にないmapped geneはnot-testedと区別して`not_in_rna_results`に保持し、Jaccardから除外。共有ID 0件は停止、80%未満は警告。詳細・テストはPhase 7計画§3。
- **P7.1完了（2026-11-28）:** 比較専用純粋関数とsynthetic testを実装。full edgeを入力DAR/referenceから再構築して内容を照合し、未検定・RNA不在・unmappedを区別する。ローカルPython 3.12の関連77件と全体308件が成功。実装commit `f6087b0`のGitHub Actions run `46191886709`はUbuntu/Windows × Python 3.11/3.12の4環境すべて成功。A・B最終GO、CがP7.1完了とP7.2着手を判断。実データ・CLI・外部通信には未着手。
- **P7.2完了（2026-11-28）:** 検証専用ローカルCLI、排他的予約・未完了/完了marker・hash検証、型付きcontrast/transform settings、合成I/Oテストを実装。関連106件成功。実装commit `cdaf2a0`のGitHub Actions run `46217008356`はUbuntu/Windows × Python 3.11/3.12の4環境すべて成功、A・B最終監査GO、Cが完了とP7.3の限定着手を判断。実データ検証・HOMER互換性確認・公開は未完了。
- **P7.3完了:** 未記入templateと検証専用offline validatorを実装。実装commit `8850d07`でPython 3.12関連157件成功（分散推定の警告3件）、GitHub Actions run `46222558379`の4環境成功、A・B最終GO。CはP7.3完了とP7.4の限定作業を判断。実データ取得・外部通信・公開は行っていない。
- **P7.4完了:** protocol再検証と宣言hashの形式・対応を検査するoffline validatorを実装。commit `31596e3`でPython 3.12関連197件成功（分散推定の警告3件）、GitHub Actions run `46282245107`の4環境成功、A・B最終GO、Cが完了を判断。実ファイルの存在・内容hashや実データ検証は未確認。
- **P7.5完了:** 公開資料による候補比較を`docs/phase7_public_candidate_review.md`に記録、A・B最終監査GO。CはTCGAを公開資料の詳細調査対象として暫定優先しP7.6を決定。本採用や取得の許可ではなく、同一biosample・2群各3組・権利等は未確認。GSE74912原著のhg19版は現行build条件に不適合。GEO一部ページは検索保存表示に依存し、直接再確認が必要。
- **P7.6完了:** 公開論文・GDC資料・公開チュートリアルの詳細調査を`docs/phase7_tcga_public_metadata_review.md`に記録し、A・B再監査GO、C完了判断。食道がん2群を暫定優先するが1:1・独立性・raw count・anchor・利用条件は未確定。当時の次の補助資料1件にはユーザーの明示許可が必要だった。その後に許可を得てローカル確認した。
- **Status:** Phase 4完了（2026-09-20）。commit `d2674ec`のGitHub Actions（run `35507389636`、
  Ubuntu/Windows × Python 3.11/3.12の4環境）は成功。監査役A・Bの指摘（ORA背景遺伝子の
  定義・件数の表示、`mixed_accessibility`の方向非依存ラベル、README/CHANGELOG/PLANの整合、
  contrast未指定テスト）を是正し、A・B再監査で双方GO。Level 2/3のUI・処理・exportは追加していない。
  是正commit `7aa6da5`の4環境CIも成功。監査役Cの判断（2026-09-20）: Phase 4はCI成功をもって
  クローズし、DAR contrastの取り違えは検出不能であることをREADMEとUI注記に明記（文言のみ）、
  ORA結果CSVの上書きは文書化のまま許容（Phase 5でORA exportを触る場合は実行ID付き名称を検討）、
  ローカルPython 3.9環境の失敗はCONTRIBUTING.mdの3.11/3.12要件どおりで許容とした。
- **Last implementation commits:** `2c9acd1`（Phase 4 Level 1 integration UI、local ORA、共有
  export/provenance）、`e2922b9`（Integration provenanceとORA履歴）、`d2674ec`（ORA背景説明）。
- **Last verified CI:** run `35509331905`、`7aa6da5`（A・B GO後のPhase 4是正commit）、
  4環境すべて成功（2026-09-20確認）。run `35507389636`（`d2674ec`）も4環境成功。
- **Phase 3 completion:** 監査役A・Bが最終GO、`e43801f`の4環境CI成功（run `35482053565`）。
  計画判断は監査役C（gene ID共有0件のみ停止、80%未満は強い警告、双方未検定は
  `both_not_tested`）。詳細は設計書§6.3・§8・§10と`docs/phase3_implementation_plan.md`。
- **Phase 4 gate:** 監査役A・Bはcommit `0984639`のPhase 4計画にGOを発行済み。
- **Verification:** Integration関連4テストファイル（enrichment / integration UI / multiomics /
  ATAC UI）18件がローカルで成功。全体テスト122件のうち9件は、ローカルPyDESeq2 0.4.12の
  API不一致（`DeseqDataSet`が`design=`を受けない）による既知の失敗で、Phase 4変更起因ではない
  （CIでは全件成功）。
- **Phase 4 completion audit:** 監査役A・Bとも再監査でGO。Aは以下2点をPhase 4完了の
  ブロッカーではないと判断した。
- **OPEN QUESTIONS:** なし。残存事項（非ブロッカー）: 設計書のLevel 1/2/3ステージ1行表示は
  未実装（Phase 5で扱う）。DAR contrastのラベルは利用者入力のため、入力誤りはデータから
  検出できない（ラベル未指定・不一致は実行を拒否する）。
- **Phase 4→5 transition audit:** 監査役Aは実装CONDITIONAL NO-GO・計画のみGO、監査役Bは
  CONDITIONAL NO-GO（実装前にCの決定と着手記録が必要）。指摘の設計上の論点9件とBの質問3件を
  監査役Cが決定し、`docs/phase5_implementation_plan.md`に記録した。
- **Phase 5 gate:** 監査役A・Bが`docs/phase5_implementation_plan.md`（§5・§5.9の追記反映済み）にGOを発行し、
  監査役Cが着手を決定した（2026-09-20）。GOの内容: D1は不変条件I-1.5の明確化であり再解釈ではない
  （A・B確認）。Level 1再実行時にORA・TF・motifのsession結果を消去するPhase 4挙動の変更は承認済み。
  Phase 5実装の完了は、実装後監査で監査役A・Bの両GO（コード・テスト・export/provenance・CI）を得るまで
  宣言しない。Phase 6へは進まない。
- **Phase 5 implementation status:** 計画書§7のステップ1〜7を実装した（`brim_tf_integration.py`、Integrationサブタブの
  レベル2 UI、`tf_collectri_meta`とLevel 2専用の無効化、export・manifest、文書）。Level 1再実行でORA・Level 2・motifの
  保存結果を消去するPhase 4挙動の変更（承認済み）も含む。ローカルの全体テストは184件成功、9件は既知のPyDESeq2
  API不一致（Phase 5起因ではない）。陰性対照は固定seed 0で期待どおり（調整なし）。Level 3/motif、新規ネットワーク通信・
  依存関係、RNA-only workflowの変更はない。
- **Phase 5 CI status:** 実装commit `dabbb32` のrun `35518519244` は、Ubuntu 3.11/3.12とWindows 3.11が成功、
  **Windows 3.12が失敗**した。失敗時のログはGitHubへのサインインが必要で閲覧できず、失敗したテストと原因は未確認のまま。
  同runの所要時間は従来の約8分から33〜57分に増えており（追加したAppTestが遅い）、AppTestの既定タイムアウト60秒を超えた
  疑いがあるが、確認していない。是正commit `9f4142d`（AppTestのタイムアウト300秒、Level 1のボタン実行を1回にして
  約4割短縮、監査役Aの指摘の是正）のrun `35522031618` は4環境すべて成功（22.5〜36.8分）。**残る不確実性:**
  `dabbb32`の失敗の原因は不明で、成功は1回分の標本である。300秒に広げたタイムアウトは本当のハングを隠し得る。
  **追記（2026-09-21）:** コードが`9f4142d`と同一の文書のみのcommit `cd0a2a4`（run `35524297161`）でも、Windows/3.12だけが
  54分で失敗した（他の3環境は成功）。同じコードは`9f4142d`（28分）、`d1f7a9d`（41.5分）、`5ea922a`（36分）では成功している。
  したがって失敗はコードの変更に起因しない断続的なもの（Windows/3.12で約5回中2回）で、失敗時の所要時間が成功時より
  長い点は時間切れの疑いと整合するが、ログ（サインインが必要）を見られないため原因は未確認のまま。
  **追記2（2026-09-21、Phase 6のcommitでの再発）:** Phase 6ステップ2のcommit `b1bfd94`（run `35526734030`）でも
  Windows/3.12だけが45分で失敗した（「Run baseline tests」のステップ）。同じコードを含む後続のPhase 6 commit
  （`ca070cd`、`80f1038`、`15a84ab`）と`9f04bda`は4環境とも成功した。Windows/3.12の失敗は、テスト追加後の約9回中3回
  （`dabbb32`、`cd0a2a4`、`b1bfd94`）で、いずれもコード起因でなく、失敗した回だけ所要時間が長い。計画書D16に従い、
  **原因を特定するまで次のステップ（ステップ6・7のpush以降）へ進まない。** 失敗したテスト名の確認（ログの閲覧）が必要で、
  私にはできない。ステップ6・7の実装は、ローカルで未コミットのまま保留している。
  次のいずれかで解消できる（必須ではない）: Windowsジョブの再実行を重ねて安定性を確認する、または`dabbb32`のログを
  サイン済みのUIで確認して失敗したテストを特定する。
- **Phase 5 completion audit:** 監査役A・Bとも、commit `9f4142d` に対する実装後監査でGO（2026-09-21）。
  Aは設計・科学的整合性・不変条件（I-1〜I-6）・決定D1〜D9への適合を確認し、B（実装・検証証拠）はテスト
  （Phase 5関連94件成功）、既存テストの弱体化がないこと、モジュール境界、CI証拠を確認した。Bは`dabbb32`の失敗を
  「原因不明の残余リスク」として明記したうえでGOとした。全体テストはローカルで184件成功、9件は既知のPyDESeq2 API不一致。
- **Phase 5 verification scope:** 検証は決定的な合成データ（仕込みTFと陰性対照、固定seed 0）で行った。実データでの
  検証ではなく、生物学的な妥当性を示すものではない。
- **OPEN QUESTIONS（ユーザーへ、非ブロッカー）:** AGENTS.md I-1.5に、設計書§12.2の明確化（Level 2の背景遺伝子の定義）への
  参照を1行追記するか。監査役Cは不変条件本文を編集できない。「追記しない」場合は設計書§12.2の注記とA・BのGOが正となる。
  残存事項: DAR contrastのラベルは利用者入力で、入力誤りは検出できない（未指定・不一致は実行を拒否する）。ORA結果CSVは
  同一class再実行で最新に置き換わる（履歴は追記）。
- **Phase 5→6 transition audit（2026-09-21）:** 監査役A・Bとも、Phase 6の**計画のみGO**、実装はNO-GO
  （Aは論点20件、Bは質問8件と、別ブロック`tf_level3`・AppTest少数化・合成HOMER風fixtureの推奨を提示）。
  監査役Cが全論点を決定し、`docs/phase6_implementation_plan.md`に記録した。Cが決定せず残したもの: AGENTS.md
  不変条件本文の編集（ユーザー）、実際のHOMER出力・公式仕様との突合（Phase 7）、`dabbb32`のWindows 3.12失敗の原因特定。
- **Phase 6 gate（通過、2026-09-21）:** 監査役A・Bが`docs/phase6_implementation_plan.md`（計画レビュー後の§7を含む）にGOを
  発行し、監査役Cが着手を決定した。両監査役は、D14（`tests/test_tf_integration_ui.py`のLevel 3不在を確認していた2つの
  アサーションの置換）が「有効なテストの弱体化」に当たらないことを明示的に確認した（Level 3が実装されると事実でなくなるため）。
  CIの事実: run `35522031618`（`9f4142d`）は4ジョブすべて成功。`cd0a2a4`以降の文書のみのcommitのCIは実行中で、結果は
  確認でき次第ここへ追記する（文書以外が原因の失敗なら、ステップ1の前にCへ差し戻す）。`dabbb32`のWindows/3.12の失敗は
  原因不明の残余リスクのまま（緩和策: AppTestは3件以内、CIチェックポイントでWindows/3.12を再実行して記録する）。
- **Phase 6 implementation status（着手時の記録）:** 計画書§5のステップ1〜8（§7の改訂反映済み）の順に進める。完了は、実装後監査で
  監査役A・Bの両GO（コード・テスト・export・provenance・CI）を得るまで宣言しない。HOMERのパーサは実際の出力に対して
  未検証（ヘッダーの綴りは記憶に基づく）で、実データでの検証はPhase 7に送る。
- **Phase 6 progress:** ステップ1（peak集合・BED・コマンド文・README・bundle: `brim_motif_import.py`、
  `tests/motif_support.py`、`tests/test_motif_import.py` 18件）を実装した。既存の`export_peaks_as_bed`は無変更で、
  既存テストは変更していない。
  ステップ2（HOMER・汎用CSV/TSVの読込みと検証）とステップ3（TFシンボル正規化、peak集合への紐付け、Level 2表との結合、
  `tf_level3`ブロックとexportファイルの構築）も実装した（`tests/test_motif_import.py` 58件）。
  ステップ4（`invalidate_tf_level2_results`がmotif状態と`tf_level3`をインラインで消去、`reset_motif_results`と
  `_current_motif_state`の追加。既存テストは無変更で通る）も実装した（`tests/test_motif_import_ui.py`）。
  ステップ5（UI）も実装した: Level 3ブロック（BED準備・ZIPダウンロード・コマンド表示・結果import・motif列・
  バッジ・未照合一覧・限界）、Level 2表へのmotif列の結合、ステージ表示の更新。計画書D14の2つのアサーション
  （`tests/test_tf_integration_ui.py`の244・393行）を「Level 2の後」を含む新しい文言の確認へ置換し、Level 2の前に
  Level 3が描画されないことの確認を2つ追加した（他の既存テストは無変更で通る）。AppTestは2件（上限3件）。
  ステップ6（export・manifestの`tf_level3`: 現在のLevel 2とpeak集合が一致するときだけ、現在の状態から再構築して出力。
  保存済みのコピーは出力しない）とステップ7（設計書§12.4・§14.3、ARCHITECTURE、README、CHANGELOG、
  `docs/motif_analysis_guide.md`）も実装した。AppTestは3件（上限どおり）。
- **Phase 6 Step 8の履歴:** commit `60f7702`の4環境CI結果確認、実際のアップロード経路の手動確認（CIではない手動確認として
  記録）、監査役A・Bの実装後最終監査。ステップ3後のCIチェックポイント1の結果は確認でき次第記録する。
  **追記（2026-11-28）:** `60f7702` run `36985944465`は4環境成功。最新`7e79070` run `36986513623`はWindows 3.12のみ失敗し、ユーザー提供ログで`test_ora_export_keeps_each_same_class_execution_with_its_class_name`のAppTest 60秒タイムアウト（1 failed、282 passed）と確認。遅延・ハングの根本原因は未確定。監査役Cは既存の重いUIテストと同じ300秒への局所変更を決定（詳細はPhase 6計画D16）。CIとWindows再実行、手動アップロード確認、A/B最終監査は未完了。
  timeout変更後のローカル関連テスト（integration UI/enrichment、multiomics、TF integration UI/core、motif UI/core）は169件成功（Python 3.9）。
  **CI確認（2026-11-28）:** commit `76cca5e`、run `46176993508`の初回はUbuntu/Windows × Python 3.11/3.12の4環境すべて成功。ユーザーがWindows/Python 3.12のみ再実行し、attempt 2も成功（32分17秒）。60秒超過の根本原因が解明されたことを意味せず、以前の他runの失敗原因も未確認。残りは人工サンプルとmotifの実アップロード経路の手動確認、監査役A・Bの実装後最終監査。
  **手動確認（2026-11-28、CIとは別）:** Windows・Python 3.12環境の実画面で人工RNA 12サンプルのDEG（treat a vs control）、対応人工ATAC count 60 peakのDAR、Mouse/mm10・人工user mapping、共有60遺伝子のLevel 1と`discordant_open_down`のLevel 2を確認。実ファイル選択から人工汎用CSV（Gata3 padj 0.01、Nfkb1 padj 0.04）をopeningとしてimportし、2件matchedと別背景警告を確認。閾値・mm10はテスト上の仮定であり、外部ツールを実行した結果ではない（`synthetic test only`と記録）。HOMER実出力や生物学的妥当性は未検証。監査役A・B最終GO、Cは残余事項を明記してPhase 6完了と判断。
  **追記（2026-10-02）:** ステップ6・7と監査是正を含むローカル全体テストは270件成功。9件の失敗は既知の
  PyDESeq2 API不一致（`DeseqDataSet`が`design=`を受けない）で、今回の変更に触れないRNA/DAR実エンジン経路で発生した。
  motif関連83件は全件成功。監査役A・Bはcommit/CI前の再監査でGO。Phase 6の完了判定はpush後のCI・実アップロード経路の
  手動確認・A/Bの最終監査まで保留する。
  **追記（2026-10-02、Step 8）:** commit `0202941` のGitHub Actions run `36952839385` は、
  Ubuntu/Windows × Python 3.11/3.12 の4環境すべて成功した（Windows 3.12を含む）。ローカルでは
  `tests/test_motif_import.py` と `tests/test_motif_import_ui.py` の83件が成功した。既存の要件だけを
  `.venv` に導入した通常のStreamlit実行環境で、トップページと `/_stcore/health` はいずれも200を返した。
  一方、実行環境が公開する埋め込みブラウザはローカルサーバーから隔離され、PC上のEdgeも自動操作対象として
  公開されないため、実際のファイルアップロード経路の手動確認は未実施である。これはCI/AppTestとは別の
  必須確認として残す。
  **追記（2026-10-02、サンプルデータのDEG停止修正）:** 同梱RNAサンプルに重複した遺伝子シンボル
  （`Flg`、`Ocln`）があり、サンプル読込だけが既存の重複行合算処理を通らなかったため、DEG実行時に
  `cannot reindex on an axis with duplicate labels` が発生した。サンプル読込にも同じ合算処理を適用し、
  合算件数を画面とRNA provenanceに記録するよう修正した。重複行を削除せず、同一シンボルのcountを合算する。
  実サンプル読込後のAnalyze操作を含む回帰テストを追加し、関連テスト17件が成功した。
  Bulk RNAの12サンプル・3群に対応する人工ATAC count/metadata/peak-gene mappingも追加し、
  ATAC関連46件のテストが成功した。新規データは操作確認用で、生物学的妥当性を示さない。
  Windows/3.12ジョブの再実行にはGitHubへのサインインが必要で、私はできない。新しいpushごとのrunを標本として記録する。
- **Phase 6時点の範囲外（履歴）:** 計画書§1で範囲外としたもの（複数ツールの併存、TF別名・family辞書、motifの
  `n_axes_supported`への算入、de novo結果の取込み、HOMER以外の専用パーサ、サンプルのmotif結果ファイル）。不変条件I-1〜I-6の
  変更、新規のネットワーク通信・依存関係・外部プロセスの実行、RNA-only workflowの変更（I-6.1）、Level 2の契約
  （`tf_candidates.csv`、`tf_level2`、`n_axes_*`）の変更、計画書D14の2つのアサーション以外の既存テストの変更・削除。

各タスクは現在Phaseの範囲のみを実装する。将来Phaseの機能を先取りしない。
Phaseを進めるときはこのファイルの「現在Phase」を更新する。
ただし、GitHub ActionsのUbuntu/Windows × Python 3.11/3.12の4環境すべてで
CI成功を確認するまでは、Phase 1の実装に着手しない。

---

## Phase 0: 安全な土台

**状態:** 完了（2026-09-04）

**作業**
- 現在版をバックアップ／tag化（v1.1.0）
- Git repositoryを準備
- OSI承認LICENSEを追加
- README.md、CHANGELOG.md、CONTRIBUTING.md を追加
- AGENTS.md、PLAN.md、ARCHITECTURE.md を配置
- 現在のテストを全件成功させる
- CIを設定する

**完了条件**
ATAC追加前のbaseline testが再現可能。

**このPhaseで触らないもの**
`Bulk_RNAseq_Analyzer.py` の解析ロジック。ドキュメントとCIのみ。

---

## Phase 0.5: 既存コードの前提整備

**状態:** 完了 — PASS WITH ISSUES（2026-09-04、ユーザー承認）
**設計書参照:** §3.4, §16.1, §16.3

このPhaseをATAC実装より前に置く理由は、統合分類のロジックが `padj_is_na`
に依存するためである。後から追加すると分類実装の書き直しが発生する。

**作業**

1. `run_deg()` に NA フラグを追加
   ```python
   res["padj_is_na"] = res["padj"].isna()
   res["lfc_is_na"] = res["log2FoldChange"].isna()
   res["padj"] = res["padj"].fillna(1.0)
   res["log2FoldChange"] = res["log2FoldChange"].fillna(0.0)
   res["stat"] = res["stat"].fillna(0.0)
   ```
   既存のfillnaは維持する。下流の挙動を変えないこと。

2. `brim_provenance.py` を新規作成
   - `file_checksum(file_obj) -> str`
   - `collect_environment() -> dict`
   - `build_manifest(inputs, settings, counts, services) -> dict`
   - `render_manifest_markdown(manifest) -> str`

3. RNA単独解析のmanifest生成を `brim_provenance.py` 経由へ移行
   既存の `reproducibility_report.json` を置き換える。

4. 外部サービス使用の明示
   - `run_online_mapping()`（mygene.info）実行前に送信先と送信内容種別を表示
   - `get_string_network_img()`（string-db.org）も同様
   - manifest に `external_services_used` を記録

5. 回帰テスト
   - `test_provenance.py` を新規作成
   - 既存RNAテストが全件成功すること

**完了条件**
既存RNA機能の出力が意味的に変化せず、NA情報とmanifestが追加されている。

**Acceptance criteria**
- 既存の全テストがパスする
- `deg_results` に `padj_is_na` / `lfc_is_na` 列が存在する
- NA件数がmanifestに記録される
- RNA count matrix の SHA-256 がmanifestに含まれる
- 外部サービス使用時に画面表示があり、manifestに記録される

**初回実装記録（監査修正前）**
- 段階1の変更前DEG・JSON・ZIP fixtureを独立コミット`22ad00b`に保存してから実装。
- 監査項目1〜5（既存6列の数値互換性、NA4ケース、結果ありExport、共有manifestの
  単体・接続、結果ありUIと外部サービス記録）をすべて検証。Phase 2への繰り延べなし。
- `Provenance/manifest.json` / `Provenance/manifest.md`を既存ZIPに追加し、
  単独ダウンロードとの内容一致をテスト。旧JSON全項目の対応表はCHANGELOGに記載。
- Windows / Python 3.12で全37テスト成功。既存3テストは変更なし。
  人工小規模データでの既存PyDESeq2 dispersion fallback警告3件あり。
- AppTestで初期起動、英語・日本語の結果あり画面、単一／複数Studyの読み込みを確認。
  HTTP通信と静的画像変換はモック。GitHub Actionsの4環境実行は未確認。

**監査後の修正範囲**
- 指摘1: 実行された外部HTTP試行を、後続処理の結果によらずセッション履歴へ保持する。
  現在の入力に属する照会と全履歴を分離し、通信結果・入力採用結果・キャッシュを記録する。
  timeout、非200、不正応答、部分的mapping、単一／複数Studyの入力検証失敗をテストする。
- 指摘2: 固定seedの実DESeq2によるindependent filtering・全ゼロ行のNAを継続テストに追加する。
  補完前NAとの一致と、independent filtering無効時のpadj復帰を検証する。
- 既存37テストと変更前fixtureは弱めず、指摘1・2は別コミットとする。
- 下記の追加的な既存機能検証とInteraction経路の修正は、ユーザー指定によりPhase 2へ繰り延べる。
- 指摘1修正時点: Windows / Python 3.12で53テスト成功（既存37件＋異常系16件）。
  既存の小規模DESeq2入力に由来する警告3件。
- 指摘2修正後: 固定seedの実DESeq2テストを追加し、全54テスト成功。
  independent filteringを実際に発生させ、全ゼロ行のNAと併せて検証。
- 最小起動確認: 初期／結果ありAppTest、モックなしPNG生成、ローカルStreamlitサーバーの
  health応答200を確認。確認用サーバーは停止済み。実外部API通信と4環境CIは未確認。

**再監査後の完了承認と残存事項**
- コミット`7a5ae25`・`59b7794`の再監査はPASS WITH ISSUES。指摘1・2の解消を確認し、
  ユーザー承認によりPhase 0.5を完了とする。
- STRING応答判定、既存機能の結果あり検証、Interaction経路のNA対応はPhase 2で扱う。
- 実外部API・Windows portable配布物の動作確認はPhase 7の前提とする。
- Phase 0.5完了承認時点では4環境CI未確認だったため、Phase 1実装の着手条件として残した。
  その後commit `29f0814`のCI #1で4環境成功を確認し、下記のとおり条件を充足した。

---

## Phase 1: ATAC core

**状態:** 完了 — PASS（再監査、2026-09-19）
**設計書参照:** §7.1–7.3, §8.1–8.2, §9, §14.1

**実装着手条件**
- GitHub Actionsで`ubuntu-latest` / `windows-latest` × Python `3.11` / `3.12`の
  4環境すべてが成功していることを確認する。
- 対象コミットとActionsの実行結果を確認する。workflow定義の存在や、
  ローカルWindows / Python 3.12での成功だけでは、この条件を満たしたことにしない。
- 成功確認まではPhase 1の実装に着手しない。

**着手条件の充足記録**
- GitHub Actions `CI #1`、commit `29f0814`、所要3m58sで4環境すべて成功。
- 成功ジョブ: Ubuntu / Python 3.11、Ubuntu / Python 3.12、Windows / Python 3.11、
  Windows / Python 3.12。
- 実行結果: `https://github.com/mokimoki-22/bulk-rnaseq-analyzer-demo/actions`
- 条件を解除したのではなく充足したため、Phase 1へ着手する。

**作業**
- `brim_atac.py` を新規作成（Streamlit非依存）
- peak count matrix の読み込みと座標解析（index形式・3列形式）
- DAR推定（pydeseq2、正規化方式の選択）
- DAR schema validation
- gene/TSS reference の読み込み（hg38, mm10）
- promoter overlap mapping
- nearest TSS mapping
- unit tests（`test_atac.py`）
- sample data（両入力モード）

**完了条件**
StreamlitなしでATAC annotationが完結し、期待edgeと一致する。
両入力モードが同一の標準DARテーブルへ収束する。

**Acceptance criteria**
- `chr1:100200-100700` 形式と3列形式の両方を解析できる
- count matrix から DAR を推定できる
- n=1 で `InsufficientSampleError` を送出する
- n=2 で警告フラグを返す（例外ではない）
- padj の NA を保持し `padj_is_na` を立てる
- start/end逆転、負座標、非数値、padj範囲外を拒否する
- promoter overlap が strand を考慮する
- nearest TSS の tie で全遺伝子を保持する
- 一対多 mapping が保持される
- 最大距離外が unmapped になる

**決定事項（2026-09-06）**
- interval joinはpandas/NumPyで自前実装する。`bioframe`は依存に追加せず、
  実測で必要性が認められた場合に公開APIの内部実装として差し替え可能に保つ。
- gene annotationはGENCODEに固定する。
  HumanはRelease 48（GRCh38/hg38）、MouseはRelease M25（GRCm38/mm10）。
  実装時点の最新版へ自動追従せず、release更新は意図的な判断として別コミットにし、
  CHANGELOGへ記録する。`references/genome_annotations/manifest.json`にrelease、
  download URL、SHA-256、生成スクリプトを記録する。
- count matrixモードの既定候補はDESeq2 median-of-ratios。ただし暗黙適用せず、
  ユーザーの明示選択を必須としprovenanceへ記録する。Phase 2 UIでは選択肢の近くに、
  globalなaccessibility変化がある場合は偏りうる旨を1行で表示する。
- 事前フィルタは既定無効。チェックボックスを有効にした場合のみ適用し、
  初期閾値は「全サンプル合計count < 10」とする。閾値は編集可能にし、
  除外件数をPhase 2 UIとprovenanceの両方へ記録する。

**Phase 1実装・検証記録（2026-09-06）**
- `brim_atac.py`、固定GENCODE gene/TSS table、生成・benchmark script、両入力モードの
  sample data、`tests/test_atac.py`を追加した。Streamlit UIとsession stateは変更していない。
- 固定seedのhg38 benchmark（200,000 peaks、78,686 reference genes）で、promoter overlap
  1.129秒、nearest TSS 2.054秒、合計3.182秒。`scripts/benchmark_atac_mapping.py`で再現可能。
  現時点では性能上の差し替え条件に該当しないため、`bioframe`は追加しない。
- 既存54件を無変更で維持し、新規34件を加えた全88テストがWindows / Python 3.12で成功。
  既存の小規模RNA fixtureに由来するPyDESeq2警告3件と、環境のpytest cache権限警告1件あり。
- 実PyDESeq2でmedian-of-ratios、total reads in peaks、user-supplied size factorsの3経路、
  同梱120-peak sample、all-zero peakのNAフラグを確認。
- 新規dependencyなし。Phase 2 UIが共有manifestへ接続する際は、`run_dar()`が返す
  normalization、size factors、prefilter設定・除外件数を`settings.atac` / `counts.atac`へ記録する。

---

## Phase 2: ATAC UI

**状態:** 完了 — PASS（独立監査役A・BのGO、2026-09-20）
**設計書参照:** §6.1–6.2, §11.1, §15

**完了記録:** 最終実装commit `c747f2e` のGitHub Actions run `35479948941`で、
Ubuntu/Windows × Python 3.11/3.12の4環境すべて成功。監査役A・BがGOを確認した後、
Current development statusをPhase 3へ移行した。

**作業**
- `Multi-omics` タブを追加（既存7タブ→8タブ）
- `ATAC-seq` サブタブ
- 入力モード選択／column mapping／正規化選択
- validation summary（サンプル数警告を含む）
- annotation settings
- ATAC plot／table／download
- session state追加と `reset_atac_results()`
- UI tests

**Phase 0.5監査からの繰り延べ（ユーザー指定）**
- STRING応答判定の修正（Phase 0.5再監査で発見）。
  HTTP 200かつ空本文／不正画像の場合にmanifestの`lookup_outcome`が`success`となり、
  画面表示と一致しない。HTTP通信の成功と画像取得の成功を分けて記録し、
  空応答・不正画像のテストを追加する。
  既存STRING機能の応答判定の問題であり、Phase 0.5の変更によって生じた問題ではない。
- Meta解析・TF解析・Interaction Analysisの各機能の結果を揃えた検証。
  Phase 0.5監査の指摘3から繰り延べ済み。
  理由: Phase 0.5の範囲を超え、既存全機能のテスト整備に発散するため。
- Interaction Analysis経路のpadj/LFC補完をI-1.1に適合させる。
  Phase 0.5監査の※印。初回コミット由来の既存処理であり、Phase 0.5では変更しない。

**完了条件**
RNA入力なしでATAC単独解析が完了する。

**Acceptance criteria**
- 両入力モードでATAC単独解析が通る
- サンプル数警告が表示される
- ATAC入力変更で下流結果がクリアされる
- RNAのみを使う既存操作が変化していない
- 日本語・英語の主要UIが表示される

---

## Phase 3: Integration core（レベル1）

**状態:** 完了 — PASS（監査役A・BのGO、GitHub Actions 4環境成功、2026-09-20）
**設計書参照:** §8.3–8.4, §10, §14.2

**作業**
- `brim_multiomics.py` を新規作成（Streamlit非依存）
- compatibility check
- edge classification（`rna_not_tested` / `atac_not_tested` を含む）
- gene summary（mixed accessibility の保持）
- thresholds
- unit tests（`test_multiomics.py`）
- 陰性対照テスト（§17.4）

**完了条件**
人工fixtureで全分類とmixed peakを正しく処理し、陰性対照でスコアが低下する。

**Acceptance criteria**
- 全分類を生成する
- `padj_is_na` の遺伝子が `atac_only` へ混入しない
- contrast逆向き・species不一致を拒否する
- mixed を単一方向へ潰さない
- 元edgeが失われない
- 同じ入力と設定から同じ出力を得る
- peak–gene対応をシャッフルすると concordant/discordant 比が偶然水準に近づく
- RNAラベルをシャッフルすると分類の偏りが消失する

---

**実装・検証記録（2026-09-20）**
- `brim_multiomics.py` を追加し、明示gene ID契約、compatibility check、独立閾値による
  edge分類、`both_not_tested`、gene summary、RNA-only gene、fixed-seed陰性対照を実装。
- `Bulk_RNAseq_Analyzer.py`のRNA入力・contrast・threshold resetからintegration stateを
  無効化し、ATAC入力を保持する回帰テストを追加。
- `tests/test_multiomics.py` 6件成功。GitHub Actions run `35482053565`は
  Ubuntu/Windows × Python 3.11/3.12の4環境すべて成功。

## Phase 4: Integration UI（レベル1）

**状態:** 完了（2026-09-20）— CI成功（run `35507389636`、`d2674ec`、4環境）、監査役A・Bとも再監査でGO
**設計書参照:** §6.3, §11.2, §16.2

**作業**
- `Integration` サブタブ（ATAC結果とRNA結果が揃った場合のみ表示）
- compatibility check 表示
- quadrant plot
- evidence table（edge単位／gene単位）
- class filter
- class別 KEGG／GO enrichment
- discordant群の可視性確保（下部に埋もれさせない）
- export／provenance
- UI tests

**完了条件**
BRIM sample RNAとsample ATACから一連の解析・出力が完了する。

**Acceptance criteria**
- RNA結果がない場合 Integration サブタブが表示されない
- genome build不一致・contrast方向不一致を表示する
- ATAC変更時に古い統合結果が消える
- Export に必要ファイルが含まれる

---

## Phase 5: TF候補推定（レベル2）

**状態:** 完了（2026-09-21）— 監査役A・Bが実装後監査でGO（commit `9f4142d`、run `35522031618` の4環境CI成功）。
合成データでの検証であり、生物学的検証ではない。`dabbb32`のWindows 3.12のCI失敗は原因不明の残余リスクとして記録。
**設計書参照:** §6.4, §8.5, §12.1–12.3, §14.3

**作業**
- `brim_tf_integration.py` を新規作成（Streamlit非依存）
- 背景（universe）の構築：mapped かつ tested 遺伝子
- 標的濃縮（Fisher正確検定 + BH補正）
- TF発現の結合（`deg_results` から）
- TF activity の結合（既存 `tf_collectri` / `tf_dorothea` から）
- 3軸テーブル（motif列は未実行として空欄表示）
- 段階開示UI（レベル1実行後にボタンが出る）
- unit tests（`test_tf_integration.py`）

**完了条件**
文書化した合成の陽性・陰性対照ペア（`tests/tf_support.py`、固定seed。詳細は`docs/phase5_implementation_plan.md`§5.6）で、
仕込みTFが候補として得られ、陰性対照では（この固定seedで）`padj ≤ 0.05`のTFが0個であり、背景と多重検定の扱いが結果に
明記される。実データでの検証ではなく、生物学的な妥当性を示すものではない。

**Acceptance criteria**
- Fisher検定が既知の分割表で正しい値を返す
- 背景が mapped かつ tested に限定される
- 背景の定義と件数が画面に表示される
- 遺伝子集合が20未満のとき警告フラグが立つ
- BH補正が適用される
- 3軸が単一スコアへ合成されていない
- レベル1未実行時にレベル2ボタンが出ない
- レベル2の限界（翻訳後修飾TF、DBバイアス）が画面に明示される

---

## Phase 6: motif統合（レベル3）

**状態:** 完了（2026-11-28、A・B最終GO、C判断、`76cca5e`の4環境CIとWindows 3.12再実行成功、人工データの手動UI確認済み）。計画は`docs/phase6_implementation_plan.md`
（A・B GO、Cが着手決定）。ステップ1〜7を実装した。合成データでの検証であり、HOMER見出しの認識規則は実際の出力では
未検証（Phase 7）。
**設計書参照:** §7.6, §12.4, §14.3

**作業**
- BED書き出し（`opened_peaks`, `closed_peaks`, `all_peaks_background`）
- `motif_analysis_README.txt` の生成
- 実行コマンドの提示（genome build を設定から自動補完）
- motif結果のインポートとTFシンボル正規化
- 3軸テーブルへの結合
- motif出典の記録（ツール、版、database、閾値、背景）
- unit tests
- `docs/motif_analysis_guide.md`

**完了条件**
文書化した合成データ（`tests/motif_support.py`）で、HOMER風の結果を読み込み、motif列が埋まる。出典と解析条件がmanifestに
残る。実際のツール出力・実データでの検証ではなく、生物学的な妥当性を示すものではない。

**Acceptance criteria**
- BED出力が閾値どおりのpeakを含む
- opening/closing が別ファイルに分離される
- HOMER複合名（`Stat3(Stat)/mES-...`）からシンボルを抽出できる
- 照合できなかったmotifの件数と一覧が表示される
- opening/closing が `peak_set` 列で区別される
- motif未実行時に該当列がNAとなり他軸が影響を受けない
- 入力閾値が現在のBRIM設定と食い違う場合に警告する

---

## Phase 7: 検証と公開

**状態:** 現在はGSE157359の事前確認中。P7.7の許可待ちは過去の状態であり、補助資料は許可を得てローカル確認済み。実データ検証・公開は未完了。現時点の判断と次の作業は冒頭のCurrent development statusを参照。
**設計書参照:** §17.3, §21

**前提（Phase 0.5再監査からの残存事項）**
- 実外部API（mygene.info / string-db.org）での動作確認。
- Windows portable配布物の動作確認。
  いずれも現時点では未確認。モックによるHTTPテストや開発環境での起動確認だけで、
  確認済みとして扱わない。

**作業**
- 公開paired datasetによるcase study
  - Corces et al. 2016 造血（GSE74912）— CI用軽量fixture
  - ENCODE cell line — パイプライン統一済み対照
  - TCGA ATAC atlas — peak–gene linking の照合
- 既存手法／単純nearest-geneとの比較
- wet-lab researcherによる操作確認
- installation guide と tutorial
- `CITATION.cff`
- GitHub release
- DOI対応

**完了条件**
第三者がREADMEのみで同じ結果を再現できる。

---

## Phase順序を変更してはいけない理由

- **Phase 0.5 は Phase 3 より前**：分類ロジックが `padj_is_na` に依存する
- **Phase 5・6 は Phase 7 より前**：TF軸がないと Statement of Need が成立しない
  （設計書§21.2）。レベル2の3軸はいずれもRNA由来であり、レベル3を含めて初めて
  ATACを入れた見返りが出力に現れる
