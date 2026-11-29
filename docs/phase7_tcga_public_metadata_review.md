# Phase 7 P7.6: TCGA候補の公開資料詳細調査

- 調査日: 2026-11-29（America/New_York）。対象資料は各リンクの閲覧時点のWeb版。資料更新や各ファイルの版・hashは後日再確認する。
- 範囲: 公開論文の本文、GDC公式Web資料・掲載メタデータ、および研究者による公開チュートリアルの閲覧のみ。研究用データ、sample lookup、補助ファイルのダウンロード、実解析、実protocol固定、候補の本採用はしていない。
- 判断: **候補は未確定**。次の検証に必要な1:1対応、実行前に妥当な二群、個別countファイルのアクセス・版・サイズ、方向付きanchor、再配布条件はまだ揃っていない。

## 比較群と試料対応

| 公開資料上の検討対象 | 観察 | 未確認・注意 |
| --- | --- | --- |
| 乳がん basal-like と luminal | [別の原著研究](https://aacrjournals.org/cancerres/article/80/20/4355/645886/STAT3-and-GR-Cooperate-to-Drive-Gene-Expression)はTCGAのATAC 59腫瘍（basal-like 15、luminal 44）を報告し、図4C/Dでbasal側の特定部位群のaccessibilityが高いと記載する。 | 出版社版の検索保存表示では別のRNA解析を57腫瘍（15、42）とするが、著者原稿に総数と内訳の不整合があり実数は未確認。両解析の個別試料が同一biosampleで1:1対応する証明にはならない。PAM50分類がRNA発現を利用する点もあり、RNA結果と群定義の循環・解釈への影響を検討する。資料は直接閲覧時403となり検索エンジン保存表示を参照した。特定sample IDs・生物学的独立性・具体的な単一peak/geneの方向付きanchorは未確認。 |
| 食道がん 腺がんと扁平上皮がん | [公開チュートリアル](https://rstudio-pubs-static.s3.amazonaws.com/701746_42d547b60ba444be83b4531d1dd5cbce.html)は2020年当時、RNA/ATAC barcode先頭16文字の対応例として腺がん6・扁平上皮がん10を表示。[別の原著](https://aacrjournals.org/cancerres/article/80/13/2722/640917/Lineage-Specific-Epigenomic-and-Genomic-Activation)の検索保存表示はTCGA ATACに腺がん6・扁平上皮がん12を記載。 | 対応例の現在のファイル・完全なID・各ドナーの独立性・同一biosampleを確認していない。16文字をチュートリアルはpatientと呼ぶが、GDCの階層ではsample/vial情報を含むため同義ではない。チュートリアルはATAC log2正規化値とRNA FPKM-UQを使用し、DEG/DARに使うraw countの適格性は証明しない。原著ページ直接閲覧は403。PPARGの方向付き候補を下記に示すがanchorは未確定。 |
| 腎乳頭がん KIRPのMECOM関連群 | [TCGA ATAC原著](https://pmc.ncbi.nlm.nih.gov/articles/PMC6408149/)の図3D–Iは34試料、最小群4ドナー、MECOM近傍42 peakとRNA発現の関連を示す。 | 群はATACの結果から作られ、同じデータでの再検証には選択の循環がある。事前固定条件への適合を判断できない。個別sampleのRNA/ATAC 1:1・比較群双方の独立数・単一peakとcanonical gene ID・群間RNA方向を本調査では確定できない。 |

いずれも候補探索であり、reference/test、患者、sample、anchorの採用・固定ではない。原著のFig.5のpeak–gene相関、別実験のcell line結果、Fig.7の単一例を、それぞれ必要な2群・各3組以上の対応試料におけるRNAとATACの方向付き根拠として代用しない。

乳がん論文のATAC/RNAの総数には資料版と文中の食い違いがある。出版社版の検索保存表示はATAC 59（15+44）・RNA 57（15+42）とする。[PMC著者原稿](https://pmc.ncbi.nlm.nih.gov/articles/PMC9462839/)のFig.4C/D説明はATAC 15+44だが、同本文にはATAC総数57（内訳15+44）・RNA総数59（内訳15+42）という合計不一致がある。出版社版を直接開くと403で、校正済み本文との異同は直接確認できていない。実数・対応は未確定。

[PPARGに関する別原著](https://pmc.ncbi.nlm.nih.gov/articles/PMC8026506/)の図2EはPPARG近傍enhancerについて腺がんでのaccessibilityと扁平上皮がん等との差を記載し、図2GはTCGAの腺がんで扁平上皮がんよりRNA発現が高いと報告する。ただしATAC trackにはTCGAと別研究由来が含まれるため、上記の6/10対応試料との一致、具体的peak ID・build・reference/test方向を確認するまではanchorとして固定しない。

[GDCのTCGA barcode説明](https://docs.gdc.cancer.gov/Encyclopedia/pages/TCGA_Barcode/)はparticipant、sample、vial、portion、analyte、aliquotの階層を区別する。患者ID一致だけでは同一sampleや同一biosampleを保証しない。原著の373 donorでのpaired data報告も、上記の特定2群で各3組以上の厳密な1:1対応を証明しない。

## ファイル・座標・権利

- [GDC ATAC公開ページ](https://gdc.cancer.gov/about-data/publications/ATACseq-AWG)は、pan-cancer peak setのraw insertion countsをTXT/RDSで、がん種別raw countsをZIPで、sample IDのlookup tableをTXTで列挙する。同ページのopen/controlled manifestはそれぞれ47/1ファイルと記載するが、**個々の必要ファイルがどちらに属するか、正確な版・容量・実内容はこの一覧だけでは確定できない**。マトリックスがアプリに必要な形式・整数countであるかも未検証。
- [2020年の公開チュートリアル](https://rstudio-pubs-static.s3.amazonaws.com/701746_42d547b60ba444be83b4531d1dd5cbce.html)が表示する当時のopen manifestには、`TCGA-ATAC_PanCan_Raw_Counts.txt`が約1.24×10^9 bytesと掲載されていた。これは過去の表示であり現在のサイズ・バージョン・アクセス区分の再確認ではない。他の必要ファイル・RNAデータの容量も未確認。
- [研究室の資源案内](https://www.corceslab.com/pages/Resources/)はTCGAのhg38 aligned BAMにdbGaP承認が必要と説明する。これをGDCに並ぶ個別count matrixすべてのaccess区分や座標buildの証拠として流用しない。[GDC RNA pipeline](https://docs.gdc.cancer.gov/Data/Bioinformatics_Pipelines/Expression_mRNA_Pipeline/)はGRCh38でSTAR raw read countsを作ると説明するが、候補sampleのRNAファイル、annotation release、ATAC側との完全一致・ファイル形式と容量は未確認。
- GDCの[アクセス方針](https://docs.gdc.cancer.gov/Encyclopedia/pages/Data_Access_Policy/)と[controlled access説明](https://docs.gdc.cancer.gov/Encyclopedia/pages/Controlled_Access/)を確認。open dataでも利用者の義務があり、controlled dataにはdbGaP承認が必要。個別ファイルや派生物を第三者へ再配布してよいかは未確定。データを閲覧可能であることと今回の作業許可を区別する。
- 原著の[Supplementary Material一覧](https://pmc.ncbi.nlm.nih.gov/articles/PMC6408149/)はData S1について245.9 KBと表示する。GDCはData S1をがん種・ドナー特性・sequencing統計の資料と説明するが、**内容を開いていないため、同一biosampleの対応表が入っているかは未確認**。サイズは論文ページの表示であり現在の転送サイズ・ファイル権利を保証しない。取得には別途ユーザー許可が必要。

## これから確認する事項

1. 事前に固定でき、結果依存による循環を避けた比較群と、その比較に対する原著由来のRNAおよびATAC/peak–gene各1件以上の方向付きanchorを明らかにする。
2. metadataの正当な閲覧範囲を確認し、participantとsampleの階層を区別したRNA/ATAC 1:1対応、各群3以上の独立試料を確認する。集計数だけで適格としない。
3. 具体的なファイル・版・サイズ・保存先・処理・利用条件・再配布可否を確認し、候補の本採用・研究用データや補助ファイルの取得とローカル処理に進む場合は事前にユーザーへ具体的に示して明示許可を得る。許可がないままファイルを取得しない。

## 監査と判断

- A・B文書再監査GO。乳がん論文の人数不整合と資料の直接閲覧制限を追記してから双方が再確認した。
- C判断: 公開資料だけのP7.6調査は完了。食道がんEAC/ESCCを追加調査の暫定優先対象とするが、個別の1:1対応・生物学的独立性・raw count・peak ID/build・方向付きanchor・利用/再配布条件は未確認で、本採用ではない。乳がんのRNA由来群やKIRPのATAC由来clusterには循環性の懸念がある。
- 次のP7.7案は[原著のSupplementary Material](https://pmc.ncbi.nlm.nih.gov/articles/PMC6408149/)に記載のData S1（`NIHMS1003727-supplement-Data_S1.xlsx`、ページ表示245.9 KB）**1件だけ**を取得し、公開metadataの構造と試料由来情報が照合に役立つかをローカルで確認すること。中身が同一biosample対応を証明できるかは不明であり、この1件で適格性は保証されない。
- 取得先・アクセス区分・現在サイズ・利用条件を直前に再確認し、認証・制限があれば停止。保存候補は `C:\Users\moki\Desktop\ataq_bulk\phase7_s1_review_20261129` の新規フォルダで、既存ファイルを上書きせず作成する。必要な列や対応の有無のみを確認し、参加者の識別を試みず個別情報を公開しない。研究count取得・解析・候補本採用・fixture生成・公開/再配布・repositoryへのcommitは含めない。追加資料は別途判断・許可が必要。
- **P7.7着手はユーザーの明示許可待ち。** P7.6計画が補助ファイルの取得を対象外とし、事前の明示許可を要求しているため。一般的な作業継続の指示をこの1件の取得許可とはみなさない。
