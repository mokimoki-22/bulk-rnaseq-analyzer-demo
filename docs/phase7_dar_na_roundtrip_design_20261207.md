# Phase 7: DAR欠損フラグの保存・再入力設計（C判断、監査待ち）

保存したDAR表の欠損は数値上の補完値とNAフラグで表される。再入力時にフラグを無視すると未検定を検定済みとして扱う。対象はこの情報損失であり、統計モデル、入力座標の自動推定や正式データセットの採用は対象外。

## Cの入力契約

- 標準名 `padj_is_na` と `lfc_is_na` の両列を認識。両方ない外部表は従来どおりpadj NAを推定し、LFC NAを拒否。片方のみは拒否し推測しない。UIの既存5列mappingは変更しない。
- 両列がある場合、boolまたは前後空白・大文字小文字を無視したtrue/false文字列のみを受け付け、空値、NA、数値0/1、他の文字、重複・紛らわしいflag列を拒否。CSV読込前に重複を検出し、False文字列を真とする暗黙変換は使わない。
- trueに対応する数値は元のNAまたは標準補完値（padj=1、LFC=0）のみ。falseは有限かつ非NA、padjは0〜1。矛盾・無限値・範囲外を拒否。pvalueが存在してもpadj NAを保持し、アプリ上は未検定（not_tested）として扱う。欠損原因や真の生物学的効果は推測しない。
- 保存済み分類や変動方向を信頼せず、現在の閾値・flagsで再計算。NA優先を維持。明示flagsの場合、その各軸の由来とそれぞれのtrue行数をvalidation記録と最終manifestに届くprovenanceに記録。flagsなしは従来どおり各数値のNAから推定し、既存の記録構造を保つ。flagsなし時は既存の座標等のtransform契約を保つ。
- 0/1-basedは利用者が明示し既存の座標変換と既存peak_idの扱いを維持。自動推定や既存IDの変更はしない。
- DAR検証ボタンの各試行前に、contrast不足・読込失敗を含め旧ATAC結果、入力派生表、mapping、およびLevel 1/ORA/TF/motif/partialや旧ZIPを既存の失効機構で消す。アップロードwidgetと元ファイルは保護する。失敗は既存の画面上のエラーとして示し、握りつぶさない。

## 合成データによる受入条件

1. アプリ自身の `dar_standardized.csv` を再入力し、全行のflags・分類・数値を照合。現在閾値を変更した再分類も確認。実データは公開fixtureにしない。
2. 両flagsのtrue+NA/補完値、false+合法の0/1、pvalueありpadj NA、両列なし、片列のみ、bool・大文字小文字・空白、NA・数値・不正文字、数値矛盾、重複列、無限値・境界値を確認。pvalueありpadj NAの行が分類・下流出力で未検定となることを確認。外部表のflagなしLFC NA拒否は既存入口の契約に限定し、その既存テストを維持。
3. 0/1-based、peak_idあり/なし、validationと共有manifestの由来を確認。失敗後に古いstateやZIPが残らないことをcontrast不足・不正入力で確認する。
4. 既存core/UI/統合/出力の関連回帰と最小起動を確認。既存テストは削除・skip・弱化しない。実装前に独立監査A/B双方のGO、実装後に事後監査を受ける。

2026-12-07: Cは従来入口との互換を重視し、片flagの推定とflagなしLFC NAの許容を採用しないと判断。A/Bの独立した設計再監査待ち。製品実装・正式case・Phase完了の承認ではない。

2026-12-07 監査A指摘により、pvalueありpadj NAの未検定分類と、欠損原因の不推測を区別した。flagsが元からない数値1/0は、欠損の補完値か実値か復元できない。明示flagsの場合に各軸の由来を記録する。設計再監査待ち。

## 監査B指摘に対するCの具体化（2026-12-07、A/B再監査待ち）

- CSV原文の標準flagは前後空白を除きcasefoldで認識し、値も前後空白・大小文字を無視したtrue/falseのみ許可。直接DataFrameのboolも許可し、文字列や数値の0/1、空、欠損は拒否する。
- pandasが重複名を補正する前に同一入力snapshotの生ヘッダをCSV構文として確認し、標準flagの正規化後重複を拒否。column_mapによる標準flagの別用途への使用、非flagの標準flagへの変換・衝突を拒否。直接DataFrameの重複も拒否。他列・alias・既存の任意mappingは原則維持。
- ヘッダ読込失敗を含む各失敗時には `atac_input_df` を消去し、`reset_atac_results()` で検証結果・解析結果・mapping・全下流を失効。アップローダ、選択ファイルsignature/provenance、入力設定は保持し、`reset_atac_input()` は使わない。DARモードで `atac_counts_df` / metadata等が残存し得る場合は同様に消す。失敗後にZIPを直接生成しても旧ATAC・下流は入らないことを試験。
- 明示flag処理の由来・各NA件数・対象行数は `report.transforms` の構造化記録とし、`ATAC/atac_validation.json` と `Provenance/manifest.json` の両方への到達を合成fixtureで確認。flagが元からない数値1/0は過去の欠損状態を復元できない。
- 既存peak_idは元の文字列であり1-based入力変換後のstart/endと一致を保証しない旨を説明。座標自動推測・ID書換えはしない。
- not_testedは分類に必要な値がないことを表し、統計検定が実行されなかったという事実を意味しない。pvalueありpadj NAを含め下流で分類を確認。
- 受入に正常再入力、片flag、重複生ヘッダ、mapping衝突、文字列0/1、値矛盾、pvalueありpadj NA、1-based、失敗後ZIP直出力を含める。既存flagなし表の試験は弱めない。

このC判断はA/Bの設計GOや実装承認に代わらない。

2026-12-07: A/B双方が独立に設計GO。Cは本Phaseの上記範囲に限る実装をNext taskと判断。実装後のA/B監査と検証が完了するまで作業完了ではない。

2026-12-07: Cは既存互換を優先し、flagsなし入力には推定由来の新規transformやJSON fieldを追加しないと明確化。明示flagsについては両JSONへ記録する。
