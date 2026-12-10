# i18n.py — Bulk RNA-seq Analyzer translations
# Supported: en, ja, zh_CN, zh_TW, es

TRANSLATIONS = {
    # ── App title & description ──────────────────────────────────────────
    "app_subtitle": {
        "en": "KEGG · GO · STRING · Deconvolution — All-in-one Bulk RNA-seq Pipeline",
        "ja": "KEGG · GO · STRING · デコンボリューション — Bulk RNA-seq オールインワン解析",
        "zh_CN": "KEGG · GO · STRING · 细胞反卷积 — Bulk RNA-seq 一体化分析流程",
        "zh_TW": "KEGG · GO · STRING · 細胞反捲積 — Bulk RNA-seq 一體化分析流程",
        "es": "KEGG · GO · STRING · Deconvolución — Pipeline integral de Bulk RNA-seq",
    },
    # ── Stepper ─────────────────────────────────────────────────────────
    "step1": {"en": "Upload & QC",     "ja": "Upload & QC",           "zh_CN": "Upload & QC",     "zh_TW": "Upload & QC",     "es": "Upload & QC"},
    "step2": {"en": "ID Mapping",      "ja": "ID Mapping",            "zh_CN": "ID Mapping",      "zh_TW": "ID Mapping",      "es": "ID Mapping"},
    "step3": {"en": "Grouping",        "ja": "Grouping",              "zh_CN": "Grouping",        "zh_TW": "Grouping",        "es": "Grouping"},
    "step4": {"en": "DEG",             "ja": "DEG Analysis",          "zh_CN": "DEG Analysis",    "zh_TW": "DEG Analysis",    "es": "DEG Analysis"},
    "step5": {"en": "Enrichment & Export","ja":"Enrichment & Export","zh_CN":"Enrichment & Export", "zh_TW":"Enrichment & Export", "es":"Enrichment & Export"},
    # ── Sidebar settings ────────────────────────────────────────────────
    "settings":        {"en": "⚙️ Settings",          "ja": "⚙️ 設定",          "zh_CN": "⚙️ 设置",     "zh_TW": "⚙️ 設定",     "es": "⚙️ Configuración"},
    "species":         {"en": "Species",               "ja": "種",               "zh_CN": "物种",        "zh_TW": "物種",        "es": "Especie"},
    "figure_font":     {"en": "Figure Font",           "ja": "図のフォント",      "zh_CN": "图形字体",    "zh_TW": "圖形字體",    "es": "Fuente de figura"},
    "threshold_settings": {"en": "📈 Threshold Settings", "ja": "📈 閾値等の設定", "zh_CN": "📈 阈值设置", "zh_TW": "📈 閾值設定", "es": "📈 Configuración de umbrales"},
    "img_export":      {"en": "Image Export Settings", "ja": "画像書き出し設定",  "zh_CN": "图像导出设置","zh_TW": "圖像匯出設定","es": "Config. de exportación"},
    "format":          {"en": "Format",                "ja": "フォーマット",      "zh_CN": "格式",        "zh_TW": "格式",        "es": "Formato"},
    "dpi":             {"en": "DPI",                   "ja": "DPI",              "zh_CN": "DPI",         "zh_TW": "DPI",         "es": "DPI"},
    "data_upload":     {"en": "📂 Data Upload",        "ja": "📂 データアップロード","zh_CN":"📂 数据上传","zh_TW":"📂 資料上傳","es":"📂 Subir datos"},
    "count_matrix_desc":{"en":"Count Matrix (CSV/TSV)\n- Rows = genes, Columns = samples\n- First column = gene names",
                         "ja":"**Count Matrix** (CSV/TSV)\n- 行 = 遺伝子, 列 = サンプル\n- 最初の列が遺伝子名",
                         "zh_CN":"**计数矩阵** (CSV/TSV)\n- 行 = 基因, 列 = 样本\n- 第一列为基因名",
                         "zh_TW":"**計數矩陣** (CSV/TSV)\n- 行 = 基因, 列 = 樣本\n- 第一列為基因名",
                         "es":"**Matriz de conteos** (CSV/TSV)\n- Filas = genes, Columnas = muestras\n- Primera columna = nombres de genes"},
    "count_matrix":    {"en": "Count Matrix",          "ja": "カウントマトリックス","zh_CN":"计数矩阵",   "zh_TW":"計數矩陣",   "es":"Matriz de conteos"},
    "input_identifiers":{"en":"🔤 Input identifiers", "ja":"🔤 入力遺伝子IDの種類","zh_CN":"🔤 输入标识符类型","zh_TW":"🔤 輸入識別符類型","es":"🔤 Identificadores de entrada"},
    "gene_id_mode":    {"en": "Gene identifiers mode","ja": "遺伝子識別子モード","zh_CN":"基因标识符模式","zh_TW":"基因識別符模式","es":"Modo de identificador génico"},
    "gene_symbol_opt": {"en": "Gene symbol (Actb, GAPDH)","ja":"Gene symbol (Actb, GAPDH)","zh_CN":"基因符号 (Actb, GAPDH)","zh_TW":"基因符號 (Actb, GAPDH)","es":"Símbolo génico (Actb, GAPDH)"},
    "gene_ids_opt":    {"en": "Gene IDs (convert to symbol)","ja":"Gene IDs (symbolに変換)","zh_CN":"基因ID (转换为符号)","zh_TW":"基因ID (轉換為符號)","es":"IDs génicos (convertir a símbolo)"},
    "id_type":         {"en": "ID type",               "ja": "IDの種類",          "zh_CN": "ID类型",      "zh_TW": "ID類型",      "es": "Tipo de ID"},
    "mapping_source":  {"en": "Mapping source",        "ja": "マッピングソース",   "zh_CN": "映射来源",    "zh_TW": "映射來源",    "es": "Fuente de mapeo"},
    "online_db":       {"en": "Online database",       "ja": "オンラインDB",       "zh_CN": "在线数据库",  "zh_TW": "線上資料庫",  "es": "Base de datos en línea"},
    "upload_map":      {"en": "Upload mapping table",  "ja": "マッピングテーブルをアップロード","zh_CN":"上传映射表","zh_TW":"上傳映射表","es":"Subir tabla de mapeo"},
    "upload_map_file": {"en": "Upload mapping table (CSV/TSV)","ja":"マッピングテーブル (CSV/TSV)","zh_CN":"上传映射表 (CSV/TSV)","zh_TW":"上傳映射表 (CSV/TSV)","es":"Subir tabla de mapeo (CSV/TSV)"},
    "drop_unmapped":   {"en": "Drop unmapped IDs",     "ja": "マッピング失敗IDを除外","zh_CN":"删除未映射ID","zh_TW":"刪除未映射ID","es":"Eliminar IDs no mapeados"},
    "quick_guide":     {"en": "💡 Quick Guide",        "ja": "💡 最小の使い方",    "zh_CN": "💡 快速指南", "zh_TW": "💡 快速指南", "es": "💡 Guía rápida"},
    "quick_guide_text":{"en":"- **Upload CSV** → **Assign groups** → **Run DEG** → Browse tabs!\n\n⚠️ On error: re-save CSV as UTF-8 and re-upload.",
                        "ja":"- **CSVアップロード**\n- **Group割り当て**\n- **DEG解析Run**\n- 順番にタブを見るだけ！\n\n⚠️ エラー時はCSVをUTF-8で保存し直して再アップロード",
                        "zh_CN":"- **上传CSV** → **分配组** → **运行DEG** → 浏览各选项卡！\n\n⚠️ 出错时：将CSV重新保存为UTF-8后重新上传。",
                        "zh_TW":"- **上傳CSV** → **分配組** → **執行DEG** → 瀏覽各分頁！\n\n⚠️ 出錯時：將CSV重新儲存為UTF-8後重新上傳。",
                        "es":"- **Subir CSV** → **Asignar grupos** → **Ejecutar DEG** → ¡Explorar pestañas!\n\n⚠️ En caso de error: guarda el CSV como UTF-8 y vuelve a subirlo."},
    "reproducibility": {"en": "📥 Reproducibility",   "ja": "📥 再現性",         "zh_CN":"📥 可重复性",  "zh_TW":"📥 可重現性",  "es":"📥 Reproducibilidad"},
    "gen_report":      {"en": "Generate Report (JSON)","ja": "レポート生成 (JSON)","zh_CN":"生成报告 (JSON)","zh_TW":"生成報告 (JSON)","es":"Generar reporte (JSON)"},
    # ── Upload prompt ────────────────────────────────────────────────────
    "upload_prompt":   {"en": "👈 Please upload a count matrix (CSV/TSV) in the Upload tab.\n\n**Example format:**\n\n| Gene | Sample1 | Sample2 | ... |\n| :--- | :--- | :--- | :--- |\n| Actb | 1240 | 1350 | ... |\n| Gapdh | 3450 | 3600 | ... |",
                        "ja": "👈 アップロードタブからカウントマトリックス（CSV/TSV）をアップロードしてください。\n\n**入力例（CSV形式）:**\n\n| Gene | Sample1 | Sample2 | ... |\n| :--- | :--- | :--- | :--- |\n| Actb | 1240 | 1350 | ... |\n| Gapdh | 3450 | 3600 | ... |",
                        "zh_CN": "👈 请在“上传”标签页上传计数矩阵（CSV/TSV）。\n\n**示例格式：**\n\n| Gene | Sample1 | Sample2 | ... |\n| :--- | :--- | :--- | :--- |\n| Actb | 1240 | 1350 | ... |\n| Gapdh | 3450 | 3600 | ... |",
                        "zh_TW": "👈 請在「上傳」分頁上傳計數矩陣（CSV/TSV）。\n\n**範例格式：**\n\n| Gene | Sample1 | Sample2 | ... |\n| :--- | :--- | :--- | :--- |\n| Actb | 1240 | 1350 | ... |\n| Gapdh | 3450 | 3600 | ... |",
                        "es": "👈 Por favor, sube una matriz de conteos (CSV/TSV) en la pestaña Upload.\n\n**Ejemplo de formato:**\n\n| Gene | Sample1 | Sample2 | ... |\n| :--- | :--- | :--- | :--- |\n| Actb | 1240 | 1350 | ... |\n| Gapdh | 3450 | 3600 | ... |"},
    "input_format":    {"en": "### 📋 Input File Format",
                        "ja": "### 📋 入力ファイル形式",
                        "zh_CN": "### 📋 输入文件格式",
                        "zh_TW": "### 📋 輸入檔案格式",
                        "es": "### 📋 Formato de archivo de entrada"},
    "count_matrix_req":{"en": "**Count Matrix** (required):",
                        "ja": "**Count Matrix** (必須):",
                        "zh_CN": "**计数矩阵**（必填）:",
                        "zh_TW": "**計數矩陣**（必填）:",
                        "es": "**Matriz de conteos** (obligatoria):"},
    # ── QC card ─────────────────────────────────────────────────────────
    "qc_ok":    {"en": "✅ OK: Ready for analysis.",        "ja": "✅ OK：解析可能です",          "zh_CN": "✅ 正常：可以进行分析",     "zh_TW": "✅ 正常：可以進行分析",     "es": "✅ OK: Listo para análisis."},
    "qc_warn":  {"en": "⚠️ Warning: Analyzable but check.", "ja": "⚠️ 注意：解析可能ですが要確認", "zh_CN": "⚠️ 警告：可分析但需检查",   "zh_TW": "⚠️ 警告：可分析但需檢查",   "es": "⚠️ Advertencia: Analizable con precaución."},
    "qc_ng":    {"en": "❌ NG: Cannot analyze.",            "ja": "❌ NG：解析不可",              "zh_CN": "❌ 无法分析",               "zh_TW": "❌ 無法分析",               "es": "❌ Error: No se puede analizar."},
    "qc_ng_detail":{"en":"Insufficient samples or no valid genes.","ja":"サンプル数不足または有効な遺伝子がありません。","zh_CN":"样本不足或无有效基因。","zh_TW":"樣本不足或無有效基因。","es":"Muestras insuficientes o sin genes válidos."},
    "qc_samples":     {"en": "Samples",              "ja": "サンプル数",    "zh_CN": "样本数",    "zh_TW": "樣本數",    "es": "Muestras"},
    "qc_genes":       {"en": "Genes",                "ja": "遺伝子数",      "zh_CN": "基因数",    "zh_TW": "基因數",    "es": "Genes"},
    "qc_missing":     {"en": "Missing values (NA)",  "ja": "欠損値 (NA)",   "zh_CN": "缺失值",    "zh_TW": "缺失值",    "es": "Valores faltantes"},
    "qc_zeros":       {"en": "Zero counts",          "ja": "ゼロカウント",  "zh_CN": "零计数",    "zh_TW": "零計數",    "es": "Conteos cero"},
    "qc_dups":        {"en": "Duplicated symbols (merged by sum)","ja":"重複symbol (sum合算)","zh_CN":"重复符号（已求和合并）","zh_TW":"重複符號（已求和合併）","es":"Símbolos duplicados (fusionados por suma)"},
    "qc_int":         {"en": "Integer counts?",      "ja": "整数カウント?", "zh_CN": "整数计数?", "zh_TW": "整數計數?", "es": "¿Conteos enteros?"},
    "qc_yes":         {"en": "Yes",                  "ja": "はい",          "zh_CN": "是",        "zh_TW": "是",        "es": "Sí"},
    "qc_float_warn":  {"en": "Warning: Float values detected","ja":"警告：小数値を検出","zh_CN":"警告：检测到浮点值","zh_TW":"警告：偵測到浮點值","es":"Advertencia: valores decimales detectados"},
    # ── Mapping summary ──────────────────────────────────────────────────
    "map_summary":    {"en": "#### Mapping Summary",   "ja": "#### マッピングサマリー","zh_CN": "#### 映射摘要","zh_TW": "#### 映射摘要","es": "#### Resumen de mapeo"},
    "total_ids":      {"en": "Total IDs",              "ja": "総ID数",         "zh_CN": "ID总数",    "zh_TW": "ID總數",    "es": "IDs totales"},
    "mapped_ids":     {"en": "Mapped IDs",             "ja": "マッピング成功", "zh_CN": "已映射ID",  "zh_TW": "已映射ID",  "es": "IDs mapeados"},
    "unmapped_ids":   {"en": "Unmapped IDs",           "ja": "マッピング失敗", "zh_CN": "未映射ID",  "zh_TW": "未映射ID",  "es": "IDs no mapeados"},
    "map_rate":       {"en": "Mapping rate",           "ja": "マッピング率",   "zh_CN": "映射率",    "zh_TW": "映射率",    "es": "Tasa de mapeo"},
    "dl_map_table":   {"en": "📥 Download Mapping Table (CSV)","ja":"📥 マッピングテーブルDL (CSV)","zh_CN":"📥 下载映射表 (CSV)","zh_TW":"📥 下載映射表 (CSV)","es":"📥 Descargar tabla de mapeo (CSV)"},
    # ── Data preview ─────────────────────────────────────────────────────
    "data_qc_preview":{"en": "📊 Data QC & Preview",   "ja": "📊 データ QC & プレビュー","zh_CN":"📊 数据 QC & 预览","zh_TW":"📊 資料 QC & 預覽","es":"📊 QC de datos & Vista previa"},
    "genes":          {"en": "Genes",                  "ja": "遺伝子数",       "zh_CN": "基因",      "zh_TW": "基因",      "es": "Genes"},
    "samples":        {"en": "Samples",                "ja": "サンプル数",     "zh_CN": "样本",      "zh_TW": "樣本",      "es": "Muestras"},
    "total_reads":    {"en": "Total Reads",            "ja": "総リード数",     "zh_CN": "总读数",    "zh_TW": "總讀數",    "es": "Lecturas totales"},
    "count_matrix_preview":{"en":"Count Matrix (top 20 rows)","ja":"カウントマトリックス (上位20行)","zh_CN":"计数矩阵（前20行）","zh_TW":"計數矩陣（前20行）","es":"Matriz de conteos (primeras 20 filas)"},
    # ── Sample grouping ───────────────────────────────────────────────────
    "sample_grouping":{"en": "🏷️ Sample Grouping",    "ja": "🏷️ サンプルグループ設定","zh_CN":"🏷️ 样本分组","zh_TW":"🏷️ 樣本分組","es":"🏷️ Agrupación de muestras"},
    "n_groups":       {"en": "Number of groups",       "ja": "グループ数",     "zh_CN": "组数",      "zh_TW": "組數",      "es": "Número de grupos"},
    "n_groups_help":  {"en": "Select the number of groups for analysis","ja":"解析に含めるグループの数を選択","zh_CN":"选择分析中的组数","zh_TW":"選擇分析中的組數","es":"Selecciona el número de grupos para el análisis"},
    "group_names_prompt":{"en":"Enter a name for each group:","ja":"各グループの名前を指定してください：","zh_CN":"请输入每个组的名称：","zh_TW":"請輸入每個組的名稱：","es":"Ingrese un nombre para cada grupo:"},
    "group":          {"en": "Group",                  "ja": "グループ",       "zh_CN": "组",        "zh_TW": "組",        "es": "Grupo"},
    "assign_samples": {"en": "Assign each sample to a group:","ja":"各サンプルのグループを指定してください：","zh_CN":"为每个样本分配组：","zh_TW":"為每個樣本分配組：","es":"Asigna cada muestra a un grupo:"},
    "groups_summary": {"en": "**Groups summary:**",   "ja": "**グループ概要:**","zh_CN":"**组摘要:**","zh_TW":"**組摘要:**","es":"**Resumen de grupos:**"},
    "empty_group_err":{"en": "⚠️ Empty groups: ","ja": "⚠️ 空のグループがあります: ","zh_CN":"⚠️ 空组: ","zh_TW":"⚠️ 空組: ","es":"⚠️ Grupos vacíos: "},
    "assign_min_one": {"en": "Please assign at least one sample to every group.","ja":"全てのグループに1つ以上のサンプルを割り当ててください。","zh_CN":"请为每个组至少分配一个样本。","zh_TW":"請為每個組至少分配一個樣本。","es":"Por favor asigna al menos una muestra a cada grupo."},
    # ── Contrast ─────────────────────────────────────────────────────────
    "contrast_sel":   {"en": "#### 🎯 Contrast Selection","ja": "#### 🎯 比較設定","zh_CN":"#### 🎯 对比选择","zh_TW":"#### 🎯 對比選擇","es":"#### 🎯 Selección de contraste"},
    "ref_group":      {"en": "Reference (control) group","ja":"Reference (対照群)","zh_CN":"参考（对照）组","zh_TW":"參考（對照）組","es":"Grupo de referencia (control)"},
    "test_group":     {"en": "Comparison (test) group","ja":"Comparison (検体群)","zh_CN":"比较（测试）组","zh_TW":"比較（測試）組","es":"Grupo de comparación (prueba)"},
    "analysis_compare":{"en":"Analysis will compare **{test}** vs **{ref}**","ja":"**{test}** vs **{ref}** を比較します","zh_CN":"分析将比较 **{test}** vs **{ref}**","zh_TW":"分析將比較 **{test}** vs **{ref}**","es":"El análisis comparará **{test}** vs **{ref}**"},
    # ── Report download ───────────────────────────────────────────────────
    "dl_report":      {"en": "📥 Reproducibility Report (JSON) — Click to download",
                       "ja": "📥 再現性レポート (JSON) — クリックしてダウンロード",
                       "zh_CN": "📥 可重复性报告 (JSON) — 点击下载",
                       "zh_TW": "📥 可重現性報告 (JSON) — 點擊下載",
                       "es": "📥 Reporte de reproducibilidad (JSON) — Clic para descargar"},
    # ── Tab names ─────────────────────────────────────────────────────────
    "tab_deg":       {"en": "🔬 DEG Analysis",       "ja": "🔬 DEG Analysis",         "zh_CN": "🔬 DEG Analysis",    "zh_TW": "🔬 DEG Analysis",    "es": "🔬 DEG Analysis"},
    "tab_sklearn":   {"en": "🤖 PCA & Clustering",     "ja": "🤖 PCA & Clustering",     "zh_CN": "🤖 PCA & Clustering","zh_TW": "🤖 PCA & Clustering","es": "🤖 PCA & Clustering"},
    "tab_go":        {"en": "🌿 GO Enrichment",       "ja": "🌿 GO Enrichment",       "zh_CN": "🌿 GO Enrichment",   "zh_TW": "🌿 GO Enrichment",   "es": "🌿 GO Enrichment"},
    "tab_kegg":      {"en": "🗺️ KEGG Pathway",        "ja": "🗺️ KEGG Pathway",        "zh_CN": "🗺️ KEGG Pathway",    "zh_TW": "🗺️ KEGG Pathway",    "es": "🗺️ KEGG Pathway"},
    "tab_gsea":      {"en": "📈 GSEA (Preranked)",    "ja": "📈 GSEA (Preranked)",    "zh_CN": "📈 GSEA (Preranked)","zh_TW": "📈 GSEA (Preranked)","es": "📈 GSEA (Preranked)"},
    "tab_tf":        {"en": "🧬 TF Activity",         "ja": "🧬 TF Activity",         "zh_CN": "🧬 TF Activity",     "zh_TW": "🧬 TF Activity",     "es": "🧬 TF Activity"},
    "tab_cibersort": {"en": "🩸 Deconvolution",       "ja": "🩸 Deconvolution",       "zh_CN": "🩸 Deconvolution",    "zh_TW": "🩸 Deconvolution",    "es": "🩸 Deconvolution"},
    "tab_string":    {"en": "🔗 STRING Network",      "ja": "🔗 STRING Network",      "zh_CN": "🔗 STRING Network",   "zh_TW": "🔗 STRING Network",   "es": "🔗 STRING Network"},
    "tab_info":      {"en": "ℹ️ Information",          "ja": "ℹ️ Information",          "zh_CN": "ℹ️ Information",     "zh_TW": "ℹ️ Information",     "es": "ℹ️ Information"},
    # ── DEG tab ───────────────────────────────────────────────────────────
    "deg_run_btn":   {"en": "▶️ Run Bulk RNA-seq DEG Analysis","ja":"▶️ Bulk RNA-seq DEG解析を実行","zh_CN":"▶️ 运行DEG分析","zh_TW":"▶️ 執行DEG分析","es":"▶️ Ejecutar análisis DEG"},
    "deg_desc":      {"en": "**DEG Analysis (Differential Expression)**\n- **What:** Extracts statistically significant Up/Down genes between groups.\n- **Method:** PyDESeq2\n- **Output:** p-value & log2FoldChange per gene.",
                      "ja": "**DEG Analysis (発現変動遺伝子解析)**\n- **内容:** 群間で発現量が統計的に有意に変化した遺伝子（Up/Down）を抽出します。\n- **技術:** Python: PyDESeq2を使用。\n- **役割:** 各遺伝子の $P$ 値と log₂FoldChange を計算します。",
                      "zh_CN":"**DEG分析（差异表达基因分析）**\n- **内容：** 提取两组之间表达量统计显著变化的基因（上调/下调）。\n- **方法：** PyDESeq2\n- **输出：** 每个基因的p值和log2倍变。",
                      "zh_TW":"**DEG分析（差異表達基因分析）**\n- **內容：** 提取兩組之間表達量統計顯著變化的基因（上調/下調）。\n- **方法：** PyDESeq2\n- **輸出：** 每個基因的p值和log2倍變。",
                      "es":"**Análisis DEG (Expresión Diferencial)**\n- **Qué:** Extrae genes significativamente regulados (arriba/abajo) entre grupos.\n- **Método:** PyDESeq2\n- **Salida:** p-valor y log2FoldChange por gen."},

    # ── Download buttons ──────────────────────────────────────────────────
    "dl_deg":        {"en": "📥 Download DEG Results (CSV)","ja":"📥 DEG結果DL (CSV)","zh_CN":"📥 下载DEG结果 (CSV)","zh_TW":"📥 下載DEG結果 (CSV)","es":"📥 Descargar resultados DEG (CSV)"},
    "dl_kegg":       {"en": "📥 Download KEGG Results (CSV)","ja":"📥 KEGG結果DL (CSV)","zh_CN":"📥 下载KEGG结果 (CSV)","zh_TW":"📥 下載KEGG結果 (CSV)","es":"📥 Descargar resultados KEGG (CSV)"},
    "dl_go":         {"en": "📥 Download GO Results (CSV)","ja":"📥 GO結果DL (CSV)","zh_CN":"📥 下载GO结果 (CSV)","zh_TW":"📥 下載GO結果 (CSV)","es":"📥 Descargar resultados GO (CSV)"},
    "dl_plot":       {"en": "📥 Download Plot","ja":"📥 プロットDL","zh_CN":"📥 下载图","zh_TW":"📥 下載圖","es":"📥 Descargar gráfico"},
    "plot_type":     {"en": "Plot Type",           "ja": "グラフの種類",      "zh_CN": "图表类型",    "zh_TW": "圖表類型",    "es": "Tipo de gráfico"},
    "bar_plot":      {"en": "Bar Plot",            "ja": "棒グラフ",          "zh_CN": "条形图",      "zh_TW": "條形圖",      "es": "Gráfico de barras"},
    "dot_plot":      {"en": "Dot Plot",            "ja": "ドットプロット",    "zh_CN": "点图",        "zh_TW": "點圖",        "es": "Gráfico de puntos"},
    "plot_custom":   {"en": "#### 🎨 Plot Customization", "ja": "#### 🎨 グラフのカスタマイズ", "zh_CN": "#### 🎨 图形自定义", "zh_TW": "#### 🎨 圖形自定義", "es": "#### 🎨 Personalización de gráfico"},
    "customization": {"en": "#### 🎨 Customization",      "ja": "#### 🎨 カスタマイズ",      "zh_CN": "#### 🎨 自定义",     "zh_TW": "#### 🎨 自定義",     "es": "#### 🎨 Personalización"},
    "font_size":     {"en": "Font Size",                   "ja": "フォントサイズ",           "zh_CN": "字体大小",           "zh_TW": "字體大小",           "es": "Tamaño de fuente"},
    "annot_size":    {"en": "Annotation Size",             "ja": "注釈サイズ",               "zh_CN": "注释大小",           "zh_TW": "注釋大小",           "es": "Tamaño de anotación"},
    "heatmap_fs":    {"en": "Heatmap Font Size",           "ja": "ヒートマップのフォントサイズ","zh_CN": "热图字体大小",      "zh_TW": "熱圖字體大小",      "es": "Tamaño de fuente de mapa de calor"},
    "color_up":      {"en": "Upregulated color",           "ja": "Upregulatedの色",          "zh_CN": "上调基因颜色",       "zh_TW": "上調基因顏色",       "es": "Color aumentado"},
    "color_down":    {"en": "Downregulated color",         "ja": "Downregulatedの色",        "zh_CN": "下调基因颜色",       "zh_TW": "下調基因顏色",       "es": "Color disminuido"},
    "results_table": {"en": "#### 📋 Results Table",      "ja": "#### 📋 解析結果テーブル",  "zh_CN": "#### 📋 结果表",     "zh_TW": "#### 📋 結果表",     "es": "#### 📋 Tabla de resultados"},
    "top_n_terms":   {"en": "Top N terms",                 "ja": "上位N項目",                "zh_CN": "前N个条目",          "zh_TW": "前N個條目",          "es": "Top N términos"},
    "top_n_paths":   {"en": "Top N pathways",              "ja": "上位Nパスウェイ",          "zh_CN": "前N个通路",          "zh_TW": "前N個通路",          "es": "Top N rutas"},
    "bar_color":     {"en": "Bar color",                   "ja": "棒グラフの色",             "zh_CN": "条形图颜色",         "zh_TW": "條形圖顏色",         "es": "Color de barra"},
    "export_data":   {"en": "#### 📥 Export Data",         "ja": "#### 📥 データの出力",     "zh_CN": "#### 📥 导出数据",   "zh_TW": "#### 📥 匯出資料",   "es": "#### 📥 Exportar datos"},
    "method":        {"en": "**Method:**",                 "ja": "**手法:**",                "zh_CN": "**方法：**",         "zh_TW": "**方法：**",         "es": "**Método:**"},
    "contrast":      {"en": "| **Contrast:**",              "ja": "| **比較条件:**",          "zh_CN": "| **对比值：**",     "zh_TW": "| **對比值：**",     "es": "| **Contraste:**"},
    "sig_matrix":    {"en": "#### Signature Matrix",       "ja": "#### シグネチャマトリックス","zh_CN": "#### 特征矩阵",      "zh_TW": "#### 特徵矩陣",      "es": "#### Matriz de firmas"},
    "sig_source":    {"en": "Signature matrix source",     "ja": "参照データの選択",          "zh_CN": "特征矩阵来源",       "zh_TW": "特徵矩陣來源",       "es": "Fuente de matriz de firmas"},
    "lm22_builtin":  {"en": "Built-in LM22 (Human)",       "ja": "内蔵 LM22 (ヒト免疫)",      "zh_CN": "内置 LM22 (人类)",   "zh_TW": "內置 LM22 (人類)",   "es": "LM22 integrado (Humano)"},
    "custom_sig":    {"en": "Upload custom signature",     "ja": "カスタムデータをアップロード","zh_CN": "上传自定义特征矩阵", "zh_TW": "上傳自定義特徵矩陣", "es": "Subir firma personalizada"},
    "cell_prop":     {"en": "#### 📊 Cell Type Proportions","ja": "#### 📊 細胞分画の推定結果","zh_CN": "#### 📊 细胞类型比例", "zh_TW": "#### 📊 細胞類型比例", "es": "#### 📊 Proporciones celulares"},
    "pipeline_over": {"en": "#### 🛠️ Pipeline Overview",     "ja": "#### 🛠️ パイプライン概要",  "zh_CN": "#### 🛠️ 流程概览",     "zh_TW": "#### 🛠️ 流程概覽",     "es": "#### 🛠️ Resumen del pipeline"},
    "info_desc_p":   {"en": "Download documents to reproduce the analysis pipeline and understand the methodologies used.",
                      "ja": "解析に使用された手法の理解や、Python上での再現を行うためのドキュメントをダウンロードできます。",
                      "zh_CN": "下载文档以重现分析流程并了解所使用的的方法。",
                      "zh_TW": "下載文件以重現分析流程並了解所使用的方法。",
                      "es": "Descarga documentos para reproducir el pipeline de análisis y entender las metodologías utilizadas."},
    "analysis_cont": {"en": "📑 Analysis Contents",       "ja": "📑 解析内容の詳細説明",     "zh_CN": "📑 分析内容",        "zh_TW": "📑 分析內容",        "es": "📑 Contenidos del análisis"},
    "repro_code":    {"en": "🐍 Reproduction Code",        "ja": "🐍 再現用コード (Python)",  "zh_CN": "🐍 重现代码",        "zh_TW": "🐍 重現程式碼",      "es": "🐍 Código de reproducción"},
    "dl_cont_pdf":   {"en": "📥 Download Contents (PDF)",  "ja": "📥 説明資料をDL (PDF)",     "zh_CN": "📥 下载内容 (PDF)",    "zh_TW": "📥 下載內容 (PDF)",    "es": "📥 Descargar contenidos (PDF)"},
    "dl_repro_pdf":  {"en": "📥 Download Repro Code (PDF)","ja": "📥 再現コードをDL (PDF)",    "zh_CN": "📥 下载重现代码 (PDF)","zh_TW": "📥 下載重現程式碼 (PDF)","es": "📥 Descargar código (PDF)"},

    # ── Language selector ─────────────────────────────────────────────────
    "language":      {"en": "🌐 Language / 言語 / Idioma", "ja": "🌐 言語 / Language", "zh_CN": "🌐 语言 / Language", "zh_TW": "🌐 語言 / Language", "es": "🌐 Idioma / Language"},

    # ── Tab descriptions (info boxes) ────────────────────────────────────
    "sklearn_desc": {
        "en":    "**PCA (Principal Component Analysis)**\n- **What:** Compresses gene expression data into 2–3 components to visualize sample similarity.\n- **Method:** scikit-learn\n- **Role:** Quality check to confirm that groups separate clearly and that there are no outliers.",
        "ja":    "**PCA (主成分分析)**\n- **内容:** 数万個の遺伝子データを2〜3の指標に圧縮し、サンプルの「似ている度合い」を可視化します。\n- **技術:** Python: scikit-learnを使用。\n- **役割:** モデル群と対照群が明確に分かれているか、外れ値がないかを確認する品質管理の必須工程です。",
        "zh_CN": "**PCA（主成分分析）**\n- **内容：** 将数万个基因数据压缩为2~3个指标，可视化样本间的相似度。\n- **方法：** scikit-learn\n- **作用：** 确认实验组和对照组是否清晰分离，以及是否存在异常值。",
        "zh_TW": "**PCA（主成分分析）**\n- **內容：** 將數萬個基因數據壓縮為2~3個指標，可視化樣本間的相似度。\n- **方法：** scikit-learn\n- **作用：** 確認實驗組和對照組是否清晰分離，以及是否存在異常值。",
        "es":    "**PCA (Análisis de Componentes Principales)**\n- **Qué:** Comprime miles de genes en 2–3 componentes para visualizar similitud entre muestras.\n- **Método:** scikit-learn\n- **Rol:** Control de calidad para confirmar separación de grupos y detectar valores atípicos.",
    },
    "kegg_desc": {
        "en":    "**KEGG Enrichment (Pathway Analysis)**\n- **What:** Identifies which metabolic/signaling pathways are overrepresented in the DEG list.\n- **Method:** GSEApy (Enrichr)\n- **Role:** Statistically proves that genes in a specific pathway cluster beyond chance.",
        "ja":    "**KEGG Enrichment (代謝パスウェイ解析)**\n- **内容:** 抽出した変動遺伝子（DEG）に、どのような代謝パスウェイが共通して含まれるかを判定します。\n- **技術:** Python: GSEApy (Enrichr)を使用。\n- **役割:** 特定の代謝経路を持つ遺伝子が、偶然以上に集まっているかを統計的に証明します。",
        "zh_CN": "**KEGG富集分析（代谢通路分析）**\n- **内容：** 判断差异基因中哪些代谢通路显著富集。\n- **方法：** GSEApy (Enrichr)\n- **作用：** 统计证明特定代谢通路中的基因并非偶然聚集。",
        "zh_TW": "**KEGG富集分析（代謝通路分析）**\n- **內容：** 判斷差異基因中哪些代謝通路顯著富集。\n- **方法：** GSEApy (Enrichr)\n- **作用：** 統計證明特定代謝通路中的基因並非偶然聚集。",
        "es":    "**Enriquecimiento KEGG (Análisis de Rutas)**\n- **Qué:** Identifica qué rutas metabólicas/señalización están sobrerrepresentadas en los DEGs.\n- **Método:** GSEApy (Enrichr)\n- **Rol:** Prueba estadísticamente que genes en una ruta específica se agrupan más allá del azar.",
    },
    "go_desc": {
        "en":    "**GO Enrichment (Gene Ontology Analysis)**\n- **What:** Identifies biological functions overrepresented in the DEG list.\n- **Method:** GSEApy (Enrichr)\n- **Role:** Statistically proves that genes with a specific function (e.g., inflammation) cluster beyond chance.",
        "ja":    "**GO Enrichment (機能濃縮解析)**\n- **内容:** 抽出した変動遺伝子（DEG）に、どのような生物学的機能が共通して含まれるかを判定します。\n- **技術:** Python: GSEApy (Enrichr)を使用。\n- **役割:** 特定の機能（例：炎症反応）を持つ遺伝子が、偶然以上に集まっているかを統計的に証明します。",
        "zh_CN": "**GO富集分析（基因本体论分析）**\n- **内容：** 判断差异基因中哪些生物学功能显著富集。\n- **方法：** GSEApy (Enrichr)\n- **作用：** 统计证明具有特定功能（如炎症反应）的基因并非偶然聚集。",
        "zh_TW": "**GO富集分析（基因本體論分析）**\n- **內容：** 判斷差異基因中哪些生物學功能顯著富集。\n- **方法：** GSEApy (Enrichr)\n- **作用：** 統計證明具有特定功能（如炎症反應）的基因並非偶然聚集。",
        "es":    "**Enriquecimiento GO (Análisis de Ontología Génica)**\n- **Qué:** Identifica funciones biológicas sobrerrepresentadas en los DEGs.\n- **Método:** GSEApy (Enrichr)\n- **Rol:** Prueba estadísticamente que genes con función específica (ej. inflamación) se agrupan más allá del azar.",
    },
    "string_desc": {
        "en":    "**STRING Network (Protein-Protein Interaction)**\n- **What:** Visualizes how DEGs are physically and functionally connected in the cell.\n- **Method:** STRING API\n- **Role:** Identifies hub proteins that are central to the interaction network, narrowing down key mechanisms.",
        "ja":    "**STRING Network (タンパク質相互作用解析)**\n- **内容:** 変動遺伝子たちが生体内でどのように物理的・機能的につながっているかをネットワーク図にします。\n- **技術:** Python: STRING APIからデータを取得。\n- **役割:** 相互作用の「ハブ」となる中心的なタンパク質を特定し、メカニズムの核心を絞り込みます。",
        "zh_CN": "**STRING网络（蛋白质相互作用分析）**\n- **内容：** 将差异基因在体内的物理和功能联系可视化为网络图。\n- **方法：** STRING API\n- **作用：** 识别相互作用网络中的关键枢纽蛋白，锁定核心机制。",
        "zh_TW": "**STRING網路（蛋白質相互作用分析）**\n- **內容：** 將差異基因在體內的物理和功能聯繫可視化為網路圖。\n- **方法：** STRING API\n- **作用：** 識別相互作用網路中的關鍵樞紐蛋白，鎖定核心機制。",
        "es":    "**Red STRING (Interacción Proteína-Proteína)**\n- **Qué:** Visualiza cómo los DEGs están conectados física y funcionalmente en la célula.\n- **Método:** STRING API\n- **Rol:** Identifica proteínas hub centrales en la red para determinar mecanismos clave.",
    },
    "gsea_desc": {
        "en":    "**GSEA (Gene Set Enrichment Analysis)**\n- **What:** Evaluates pathway activation/suppression from all gene fold-changes without a threshold.\n- **Method:** GSEApy (Preranked)\n- **Role:** Higher sensitivity than ORA; captures subtle collective changes. Strengthens paper conclusions.",
        "ja":    "**GSEA (遺伝子セット濃縮解析)**\n- **内容:** 個別の遺伝子の閾値（$P$ 値など）に頼らず、全遺伝子の「変動の傾向」からパスウェイ全体の活性化・抑制を評価します。\n- **技術:** Python: GSEApy (Prerank)を使用。\n- **役割:** 微小な変化の集合体を捉えるため、GO/KEGGよりも感度が高く、論文の説得力を強めます。",
        "zh_CN": "**GSEA（基因集富集分析）**\n- **内容：** 不依赖阈值，从所有基因的变化趋势评估通路的整体激活或抑制。\n- **方法：** GSEApy (Preranked)\n- **作用：** 灵敏度高于ORA，能捕捉微小的集体变化，增强论文说服力。",
        "zh_TW": "**GSEA（基因集富集分析）**\n- **內容：** 不依賴閾值，從所有基因的變化趨勢評估通路的整體激活或抑制。\n- **方法：** GSEApy (Preranked)\n- **作用：** 靈敏度高於ORA，能捕捉微小的集體變化，增強論文說服力。",
        "es":    "**GSEA (Análisis de Enriquecimiento de Conjuntos Génicos)**\n- **Qué:** Evalúa activación/supresión de rutas sin umbral, usando todos los cambios de expresión.\n- **Método:** GSEApy (Preranked)\n- **Rol:** Mayor sensibilidad que ORA; captura cambios colectivos sutiles.",
    },
    "tf_desc": {
        "en":    "**TF Activity Estimation (decoupleR)**\n- **What:** Estimates transcription factor activity per sample from target gene expression patterns.\n- **Method:** decoupleR (ULM/MLM) + CollecTRI/DoRothEA\n- **Role:** Identifies upstream regulators and reveals the regulatory structure of signaling pathways.",
        "ja":    "**TF Activity Estimation（転写因子活性推定）**\n- **内容:** 標的遺伝子の発現パターンから、各サンプルにおける転写因子（TF）の機能的活性を推定します。\n- **技術:** Python: decoupleR（ULM / MLM）＋ CollecTRI / DoRothEA ネットワークを使用。\n- **役割:** 上流制御因子を同定し、炎症やシグナル経路の制御構造を明らかにします。",
        "zh_CN": "**TF活性推断（decoupleR）**\n- **内容：** 从靶基因表达模式推断每个样本中转录因子（TF）的功能活性。\n- **方法：** decoupleR (ULM/MLM) + CollecTRI/DoRothEA\n- **作用：** 识别上游调控因子，揭示信号通路的调控结构。",
        "zh_TW": "**TF活性推斷（decoupleR）**\n- **內容：** 從靶基因表達模式推斷每個樣本中轉錄因子（TF）的功能活性。\n- **方法：** decoupleR (ULM/MLM) + CollecTRI/DoRothEA\n- **作用：** 識別上游調控因子，揭示信號通路的調控結構。",
        "es":    "**Estimación de Actividad TF (decoupleR)**\n- **Qué:** Estima la actividad funcional de factores de transcripción por muestra desde patrones de expresión de genes diana.\n- **Método:** decoupleR (ULM/MLM) + CollecTRI/DoRothEA\n- **Rol:** Identifica reguladores upstream y revela la estructura regulatoria de las vías de señalización.",
    },
    "ciber_desc": {
        "en":    "**Deconvolution (Cell Type Proportion Estimation)**\n- **What:** Estimates the proportion of immune and other cell types from bulk RNA-seq data.\n- **Method:** Nu-SVR (scikit-learn) — CIBERSORT-like\n- **Role:** Distinguishes whether tissue changes result from shifts in cell numbers or cell activation.",
        "ja":    "**Deconvolution (細胞分画推定)**\n- **内容:** バルクのデータから、組織内に含まれる免疫細胞や各細胞種の「構成比率」をシミュレーションします。\n- **技術:** Python: scikit-learn (NuSVR) を使用。\n- **役割:** 組織全体の変化が、細胞数の増減によるものか、細胞自体の活性化によるものかを切り分けます。",
        "zh_CN": "**细胞反卷积（细胞类型比例估算）**\n- **内容：** 从批量RNA-seq数据中模拟组织内各细胞类型（如免疫细胞）的构成比例。\n- **方法：** Nu-SVR (scikit-learn) — 类CIBERSORT方法\n- **作用：** 区分组织变化是由细胞数量变化还是细胞自身活化所致。",
        "zh_TW": "**細胞反捲積（細胞類型比例估算）**\n- **內容：** 從批量RNA-seq數據中模擬組織內各細胞類型（如免疫細胞）的構成比例。\n- **方法：** Nu-SVR (scikit-learn) — 類CIBERSORT方法\n- **作用：** 區分組織變化是由細胞數量變化還是細胞自身活化所致。",
        "es":    "**Deconvolución (Estimación de Proporción de Tipos Celulares)**\n- **Qué:** Estima la proporción de tipos celulares inmunes y otros desde datos de RNA-seq bulk.\n- **Método:** Nu-SVR (scikit-learn) — similar a CIBERSORT\n- **Rol:** Distingue si los cambios tisulares resultan de cambios en número celular o activación celular.",
    },
    # ── Tab run buttons ───────────────────────────────────────────────────
    "ml_run_btn":     {"en": "▶️ Run ML Analysis",          "ja": "▶️ ML解析を実行",          "zh_CN": "▶️ 运行ML分析",   "zh_TW": "▶️ 執行ML分析",   "es": "▶️ Ejecutar análisis ML"},
    "kegg_run_btn":   {"en": "▶️ Run KEGG Enrichment",      "ja": "▶️ KEGG解析を実行",        "zh_CN": "▶️ 运行KEGG富集", "zh_TW": "▶️ 執行KEGG富集", "es": "▶️ Ejecutar KEGG"},
    "go_run_btn":     {"en": "▶️ Run GO Enrichment",        "ja": "▶️ GO解析を実行",          "zh_CN": "▶️ 运行GO富集",   "zh_TW": "▶️ 執行GO富集",   "es": "▶️ Ejecutar GO"},
    "string_run_btn": {"en": "▶️ Run STRING Analysis",      "ja": "▶️ STRING解析を実行",      "zh_CN": "▶️ 运行STRING",   "zh_TW": "▶️ 執行STRING",   "es": "▶️ Ejecutar STRING"},
    "gsea_run_btn":   {"en": "▶️ Run Preranked GSEA",       "ja": "▶️ GSEA (Prerank) を実行", "zh_CN": "▶️ 运行GSEA",     "zh_TW": "▶️ 執行GSEA",     "es": "▶️ Ejecutar GSEA"},
    "tf_run_btn":     {"en": "▶️ Run TF Activity Estimation","ja": "▶️ TF活性推定を実行",      "zh_CN": "▶️ 运行TF活性推断","zh_TW": "▶️ 執行TF活性推斷","es": "▶️ Estimar actividad TF"},
    "ciber_run_btn":  {"en": "▶️ Run Deconvolution",        "ja": "▶️ デコンボリューション実行","zh_CN":"▶️ 运行反卷积",   "zh_TW": "▶️ 執行反捲積",   "es": "▶️ Ejecutar deconvolución"},
    # ── Tab headers ───────────────────────────────────────────────────────
    "tab_deg_h":     {"en": "🔬 DEG Analysis", "ja": "🔬 DEG Analysis", "zh_CN": "🔬 DEG Analysis", "zh_TW": "🔬 DEG Analysis", "es": "🔬 DEG Analysis"},
    "tab_sklearn_h": {"en": "🤖 PCA & Clustering (scikit-learn)",        "ja": "🤖 PCA & Clustering (scikit-learn)",  "zh_CN": "🤖 PCA & Clustering (scikit-learn)",  "zh_TW": "🤖 PCA & Clustering (scikit-learn)",  "es": "🤖 PCA & Clustering (scikit-learn)"},
    "tab_kegg_h":    {"en": "🗺️ KEGG Pathway Enrichment",               "ja": "🗺️ KEGG Pathway Enrichment",  "zh_CN": "🗺️ KEGG Pathway Enrichment",        "zh_TW": "🗺️ KEGG Pathway Enrichment",        "es": "🗺️ KEGG Pathway Enrichment"},
    "tab_go_h":      {"en": "🧩 GO Enrichment",                          "ja": "🧩 GO Enrichment",   "zh_CN": "🧩 GO Enrichment",       "zh_TW": "🧩 GO Enrichment",       "es": "🧩 GO Enrichment"},
    "tab_gsea_h":    {"en": "📈 GSEA (Gene Set Enrichment Analysis)",    "ja": "📈 GSEA (Gene Set Enrichment Analysis)",  "zh_CN": "📈 GSEA (Gene Set Enrichment Analysis)",      "zh_TW": "📈 GSEA (Gene Set Enrichment Analysis)",      "es": "📈 GSEA (Gene Set Enrichment Analysis)"},
    "tab_tf_h":      {"en": "🧬 TF Activity Estimation (decoupleR)",     "ja": "🧬 TF Activity Estimation (decoupleR)",   "zh_CN": "🧬 TF Activity Estimation (decoupleR)",   "zh_TW": "🧬 TF Activity Estimation (decoupleR)",   "es": "🧬 TF Activity Estimation (decoupleR)"},
    "tab_ciber_h":   {"en": "🩸 Cell Deconvolution (Nu-SVR)",            "ja": "🩸 Cell Deconvolution (Nu-SVR)","zh_CN": "🩸 Cell Deconvolution (Nu-SVR)",  "zh_TW": "🩸 Cell Deconvolution (Nu-SVR)",  "es": "🩸 Cell Deconvolution (Nu-SVR)"},
    "tab_string_h":  {"en": "🔗 STRING Protein–Protein Interaction Network","ja":"🔗 STRING Protein–Protein Interaction Network","zh_CN":"🔗 STRING Protein–Protein Interaction Network","zh_TW":"🔗 STRING Protein–Protein Interaction Network","es":"🔗 STRING Protein–Protein Interaction Network"},
    # ── Misc shared ───────────────────────────────────────────────────────
    "deg_not_run":   {"en": "Please run **DEG Analysis** tab first.",   "ja": "まず **DEG Analysis** タブで解析を実行してください。","zh_CN":"请先在 **DEG Analysis** 选项卡运行分析。","zh_TW":"請先在 **DEG Analysis** 分頁執行分析。","es":"Por favor ejecuta primero el análisis en la pestaña **DEG Analysis**."},
    "dl_gsea":       {"en": "📥 Download GSEA Results (CSV)",           "ja": "📥 GSEA結果DL (CSV)",         "zh_CN": "📥 下载GSEA结果",     "zh_TW": "📥 下載GSEA結果",     "es": "📥 Descargar resultados GSEA (CSV)"},
    "dl_string":     {"en": "📥 Download STRING Interactions (CSV)",    "ja": "📥 STRING結果DL (CSV)",        "zh_CN": "📥 下载STRING结果",    "zh_TW": "📥 下載STRING結果",    "es": "📥 Descargar interacciones STRING (CSV)"},
    "dl_ciber":      {"en": "📥 Download Deconvolution Results (CSV)",  "ja": "📥 デコンボリューション結果DL", "zh_CN": "📥 下载反卷积结果",    "zh_TW": "📥 下載反捲積結果",    "es": "📥 Descargar resultados de deconvolución (CSV)"},
    "string_tip":    {"en": "High-resolution network images can be obtained directly from [STRING-DB](https://string-db.org/).",
                      "ja": "高解像度ネットワーク画像は [STRING-DB](https://string-db.org/) で直接取得できます。",
                      "zh_CN": "可以直接从 [STRING-DB](https://string-db.org/) 获取高分辨率网络图像。",
                      "zh_TW": "可以直接從 [STRING-DB](https://string-db.org/) 獲取高解析度網路圖像。",
                      "es": "Las imágenes de red de alta resolución se pueden obtener directamente de [STRING-DB](https://string-db.org/)."},
    "gsea_db_label": {"en": "Gene Set Database for GSEA", "ja": "GSEA用ジーンセットデータベース", "zh_CN": "GSEA基因集数据库", "zh_TW": "GSEA基因集資料庫", "es": "Base de datos de conjuntos de genes para GSEA"},
    "top_enriched_terms": {"en": "#### 🏆 Top Enriched Terms", "ja": "#### 🏆 上位の濃縮用語", "zh_CN": "#### 🏆 前位富集条目", "zh_TW": "#### 🏆 前位富集條目", "es": "#### 🏆 Términos más enriquecidos"},
    "sig_gene_sets": {"en": "Significant Gene Sets (FDR < 0.25)", "ja": "有意な遺伝子セット (FDR < 0.25)", "zh_CN": "显著基因集 (FDR < 0.25)", "zh_TW": "顯著基因集 (FDR < 0.25)", "es": "Conjuntos de genes significativos (FDR < 0.25)"},
    "tf_desc_short": {"en": "Estimates Transcription Factor activities based on target gene expression changes.", "ja": "標的遺伝子の発現変動から逆算して、サンプルの転写因子活性を推定します。", "zh_CN": "基于靶基因表达变化评估转录因子活性。", "zh_TW": "基於靶基因表達變化評估轉錄因子活性。", "es": "Estima las actividades de los factores de transcripción basándose en los cambios de expresión de los genes diana."},
    "tf_net_label":  {"en": "TF Network Database", "ja": "TFネットワークデータベース", "zh_CN": "TF网络数据库", "zh_TW": "TF網路資料庫", "es": "Base de datos de red de TF"},
    "tf_method_label": {"en": "Analysis Method", "ja": "解析手法", "zh_CN": "分析方法", "zh_TW": "分析方法", "es": "Método de análisis"},
    "tf_method_help": {"en": "ULM is recommended for stability and fewer errors.", "ja": "ULMは計算が非常に安定しており、エラーが発生しにくいため推奨されます。", "zh_CN": "推荐使用 ULM，因为它稳定且错误较少。", "zh_TW": "推薦使用 ULM，因為它穩定且錯誤較少。", "es": "Se recomienda ULM por su estabilidad y menos errores."},
    "exclude_sex_genes": {"en": "Exclude sex chromosome genes (Xist, Kdm5d, etc.)", "ja": "性染色体遺伝子（Xist, Kdm5d等）を除外する", "zh_CN": "排除性染色体基因 (Xist, Kdm5d 等)", "zh_TW": "排除性染色體基因 (Xist, Kdm5d 等)", "es": "Excluir genes de cromosomas sexuales (Xist, Kdm5d, etc.)"},
    "net_fetch_err": {"en": "Error fetching network", "ja": "ネットワークの取得中にエラーが発生しました", "zh_CN": "获取网络时出错", "zh_TW": "獲取網路時出錯", "es": "Error al obtener la red"},
    "net_load_err":  {"en": "Could not load network", "ja": "ネットワークをロードできませんでした", "zh_CN": "无法加载网络", "zh_TW": "無法載入網路", "es": "No se pudo cargar la red"},
    "analysis_err":  {"en": "Analysis error", "ja": "分析エラー", "zh_CN": "分析错误", "zh_TW": "分析錯誤", "es": "Error de análisis"},
    "tf_estimation_done": {"en": "TF Activity estimation complete!", "ja": "TF活性推定が完了しました！", "zh_CN": "TF活性推断完成！", "zh_TW": "TF活性推斷完成！", "es": "¡Estimación de actividad TF completada!"},
    "builtin_lm22_msg": {"en": "Using built-in LM22. Upload custom signature for better accuracy.", "ja": "内蔵 LM22 を使用します。カスタムシグネチャをアップロードすると、より正確な結果が得られます。", "zh_CN": "使用内置 LM22。上传自定义特征矩阵以获得更高的准确度。", "zh_TW": "使用內置 LM22。上傳自定義特徵矩陣以獲得更高的準確度。", "es": "Usando LM22 integrado. Sube una firma personalizada para mayor precisión."},
    "deconvolution_done": {"en": "Deconvolution complete!", "ja": "デコンボリューションが完了しました！", "zh_CN": "反卷积完成！", "zh_TW": "反捲積完成！", "es": "¡Deconvolución completada!"},
    "missing_library_err": {"en": "Required libraries are not installed", "ja": "必要なライブラリがインストールされていません", "zh_CN": "未安装所需的库", "zh_TW": "未安裝所需的庫", "es": "Las librerías requeridas no están instaladas"},
    "deconvolution_err": {"en": "Deconvolution error", "ja": "デコンボリューション中にエラーが発生しました", "zh_CN": "反卷积过程中出错", "zh_TW": "反捲積過程中出錯", "es": "Error de deconvolución"},
    "custom_sig_upload_label": {"en": "Custom Signature Matrix (CSV/TSV, rows=genes, cols=cell types)", "ja": "カスタムシグネチャマトリックス (CSV/TSV, 行=遺伝子, 列=細胞種)", "zh_CN": "自定义特征矩阵 (CSV/TSV, 行=基因, 列=细胞类型)", "zh_TW": "自定義特徵矩陣 (CSV/TSV, 行=基因, 列=細胞類型)", "es": "Matriz de firmas personalizada (CSV/TSV, filas=genes, columnas=tipos celulares)"},
    "insufficient_markers_err": {"en": "Insufficient marker genes found in data. Please upload a custom signature matrix.", "ja": "マーカー遺伝子が十分にデータに含まれていません。カスタムシグネチャマトリックスをアップロードしてください。", "zh_CN": "数据中找不到足够的标志基因。请上传自定义特征矩阵。", "zh_TW": "數據中找不到足夠的標誌基因。請上傳自定義特徵矩陣。", "es": "No se encontraron suficientes genes marcadores en los datos. Por favor, sube una matriz de firmas personalizada."},
    "too_few_common_genes_err": {"en": "Too few common genes (found {n}). Please check gene name formats.", "ja": "共通遺伝子が少なすぎます ({n}個)。遺伝子名の形式を確認してください。", "zh_CN": "共同基因太少 (仅找到 {n} 个)。请检查基因名称格式。", "zh_TW": "共同基因太少 (僅找到 {n} 個)。請檢查基因名稱格式。", "es": "Muy pocos genes comunes (encontrados {n}). Por favor, comprueba los formatos de los nombres de genes."},
    "prop_label": {"en": "Estimated Proportion", "ja": "推定構成比率", "zh_CN": "预估比例", "zh_TW": "預估比例", "es": "Proporción estimada"},
    "ciber_plot_title": {"en": "Cell Type Deconvolution (Nu-SVR)", "ja": "細胞分画推定結果 (Nu-SVR)", "zh_CN": "细胞类型反卷积 (Nu-SVR)", "zh_TW": "細胞類型反捲積 (Nu-SVR)", "es": "Deconvolución de tipos celulares (Nu-SVR)"},
    "ciber_heatmap_title": {"en": "Cell Type Proportions Heatmap", "ja": "細胞分画比率ヒートマップ", "zh_CN": "细胞类型比例热图", "zh_TW": "細胞類型比例熱圖", "es": "Mapa de calor de proporciones de tipos celulares"},
    "dl_plot_btn": {"en": "📥 Download Plot ({fmt}, {dpi} DPI)", "ja": "📥 プロットを保存 ({fmt}, {dpi} DPI)", "zh_CN": "📥 保存图像 ({fmt}, {dpi} DPI)", "zh_TW": "📥 保存圖像 ({fmt}, {dpi} DPI)", "es": "📥 Guardar gráfico ({fmt}, {dpi} DPI)"},
    "up_metric": {"en": "⬆️ Upregulated", "ja": "⬆️ 発現上昇", "zh_CN": "⬆️ 表达上调", "zh_TW": "⬆️ 表達上調", "es": "⬆️ Expresión aumentada"},
    "down_metric": {"en": "⬇️ Downregulated", "ja": "⬇️ 発現低下", "zh_CN": "⬇️ 表达下调", "zh_TW": "⬇️ 表達下調", "es": "⬇️ Expresión disminuida"},
    "total_metric": {"en": "Total DEGs", "ja": "合計 DEG 数", "zh_CN": "差异基因总数", "zh_TW": "差異基因總數", "es": "Total de DEGs"},
    "volcano_plot_title": {"en": "#### 🌋 Volcano Plot", "ja": "#### 🌋 ボルケーノプロット", "zh_CN": "#### 🌋 火山图", "zh_TW": "#### 🌋 火山圖", "es": "#### 🌋 Gráfico de volcán"},
    "ma_plot_title": {"en": "#### 📈 MA Plot", "ja": "#### 📈 MAプロット", "zh_CN": "#### 📈 MA图", "zh_TW": "#### 📈 MA圖", "es": "#### 📈 Gráfico MA"},
    "lfc_label": {"en": "log₂ Fold Change", "ja": "log₂ Fold Change", "zh_CN": "log₂ 差异倍数", "zh_TW": "log₂ 差異倍數", "es": "log₂ Fold Change"},
    "padj_label": {"en": "-log10 (padj)", "ja": "-log10 (padj)", "zh_CN": "-log10 (padj)", "zh_TW": "-log10 (padj)", "es": "-log10 (padj)"},
    "mean_expr_label": {"en": "Mean Expression (log scale)", "ja": "Mean Expression (log scale)", "zh_CN": "Mean Expression (log scale)", "zh_TW": "Mean Expression (log scale)", "es": "Mean Expression (log scale)"},
    "volcano_plot_title_internal": {"en": "Volcano Plot", "ja": "Volcano Plot", "zh_CN": "Volcano Plot", "zh_TW": "Volcano Plot", "es": "Volcano Plot"},
    "ma_plot_title_internal": {"en": "MA Plot", "ja": "MA Plot", "zh_CN": "MA Plot", "zh_TW": "MA Plot", "es": "MA Plot"},
    "deg_table_title": {"en": "#### 📋 DEG Results Table", "ja": "#### 📋 DEG 解析結果テーブル", "zh_CN": "#### 📋 DEG 分析结果表", "zh_TW": "#### 📋 DEG 分析結果表", "es": "#### 📋 Tabla de resultados DEG"},
    "samples_grouped_label": {"en": "Samples (grouped by condition)", "ja": "サンプル (条件ごとにグループ化)", "zh_CN": "样本 (按条件分组)", "zh_TW": "樣本 (按條件分組)", "es": "Muestras (agrupadas por condición)"},
    "venn_title": {"en": "#### 🎡 Multi-Group Venn Diagram", "ja": "#### 🎡 複数群比較ベン図", "zh_CN": "#### 🎡 多组韦恩图", "zh_TW": "#### 🎡 多組韋恩圖", "es": "#### 🎡 Diagrama de Venn multigrupo"},
    "venn_desc": {"en": "Show overlap of DEGs between multiple treatment groups vs Reference.", "ja": "複数の検体群 vs 対照群 の発現変動遺伝子（DEG）の重なりを表示します。", "zh_CN": "显示多个治疗组与对照组之间 DEG 的交集。", "zh_TW": "顯示多個治療組與對照組之間 DEG 的交集。", "es": "Muestra el solapamiento de DEGs entre múltiples grupos de tratamiento vs Referencia."},
    "venn_groups_sel": {"en": "Select treatment groups to compare", "ja": "比較する検体群を選択してください", "zh_CN": "选择要比较的治疗组", "zh_TW": "選擇要比較的治療組", "es": "Seleccionar grupos de tratamiento para comparar"},
    "venn_run_btn": {"en": "🚀 Generate Venn Diagram", "ja": "🚀 ベン図を生成", "zh_CN": "🚀 生成韦恩图", "zh_TW": "🚀 生成韋恩圖", "es": "🚀 Generar diagrama de Venn"},
    "venn_dl_btn": {"en": "📥 Download Venn Overlap (CSV)", "ja": "📥 ベン図の重複リストを保存", "zh_CN": "📥 下载韦恩图交集列表", "zh_TW": "📥 下載韋恩圖交集列表", "es": "📥 Descargar solapamiento de Venn"},
    "theme":         {"en": "🌓 Appearance",         "ja": "🌓 外観設定",      "zh_CN": "🌓 外观",        "zh_TW": "🌓 外觀",        "es": "🌓 Apariencia"},
    "theme_light":   {"en": "Light Mode",            "ja": "ライトモード",     "zh_CN": "浅色模式",      "zh_TW": "淺色模式",      "es": "Modo claro"},
    "theme_dark":    {"en": "Dark Mode",             "ja": "ダークモード",      "zh_CN": "深色模式",      "zh_TW": "深色模式",      "es": "Modo oscuro"},
    "condition":     {"en": "Condition",             "ja": "条件",            "zh_CN": "条件",          "zh_TW": "條件",          "es": "Condición"},
    "top_tf_h_title":{"en": "Top {n} Variable TFs ({net})", "ja": "変動の大きい上位{n}個のTF ({net})", "zh_CN": "前 {n} 个差异转录因子 ({net})", "zh_TW": "前 {n} 個差異轉錄因子 ({net})", "es": "Top {n} TFs variables ({net})"},
    "high_conf_tf_h_title": {"en": "High-confidence TFs (Intersection of {n} nets)", "ja": "高信頼性TF ({n}ネットワークの共通項目)", "zh_CN": "高置信度TF ({n}个网络的交集)", "zh_TW": "高置信度TF ({n}個網絡的交集)", "es": "TFs de alta confianza (Intersección de {n} redes)"},
    "dl_tf_mat":     {"en": "📥 Download {name} Matrix", "ja": "📥 {name} マトリックスを保存", "zh_CN": "📥 下载 {name} 矩阵", "zh_TW": "📥 下載 {name} 矩陣", "es": "📥 Descargar matriz {name}"},
    "dl_inter_tf":   {"en": "📥 Download Intersection TF List", "ja": "📥 共通TFリストを保存", "zh_CN": "📥 下载交集TF列表", "zh_TW": "📥 下載交集TF列表", "es": "📥 Descargar lista de TFs de intersección"},
    "gsea_err":      {"en": "GSEApy analysis error", "ja": "GSEApy解析エラー", "zh_CN": "GSEApy分析错误", "zh_TW": "GSEApy分析錯誤", "es": "Error de análisis de GSEApy"},
    "decoupler_missing_err": {"en": "decoupleR is not installed. Run 'pip install decoupler-py'.", "ja": "decoupleR パッケージがインストールされていません。'pip install decoupler-py' を実行してください。", "zh_CN": "未安装 decoupleR。请运行 'pip install decoupler-py'。", "zh_TW": "未安裝 decoupleR。請執行 'pip install decoupler-py'。", "es": "decoupleR no está instalado. Ejecuta 'pip install decoupler-py'."},
    "net_intersection_warn": {"en": "⚠️ High-confidence (Intersection) is empty. Try increasing N.", "ja": "⚠️ 高信頼性項目（共通項目）が空です。Nを増やしてみてください。", "zh_CN": "⚠️ 高置信度（交集）为空。尝试增加 N。", "zh_TW": "⚠️ 高置信度（交集）為空。嘗試增加 N。", "es": "⚠️ La intersección de alta confianza está vacía. Intenta aumentar N."},
    "ml_running":      {"en": "Running dimensionality reduction & clustering...", "ja": "次元圧縮とクラスタリングを実行中...", "zh_CN": "正在运行降维和聚类...", "zh_TW": "正在執行降維和聚類...", "es": "Ejecutando reducción de dimensionalidad y clustering..."},
    "pca_plot_title":  {"en": "#### 🔍 PCA Plot", "ja": "#### 🔍 PCA プロット", "zh_CN": "#### 🔍 PCA 图", "zh_TW": "#### 🔍 PCA 圖", "es": "#### 🔍 Gráfico PCA"},
    "pca_internal_title": {"en": "Principal Component Analysis", "ja": "Principal Component Analysis (PCA)", "zh_CN": "Principal Component Analysis (PCA)", "zh_TW": "Principal Component Analysis (PCA)", "es": "Principal Component Analysis"},
    "tsne_plot_title": {"en": "#### 🗺️ t-SNE Plot", "ja": "#### 🗺️ t-SNE プロット", "zh_CN": "#### 🗺️ t-SNE 图", "zh_TW": "#### 🗺️ t-SNE 圖", "es": "#### 🗺️ Gráfico t-SNE"},
    "tsne_dim1":       {"en": "t-SNE Dimension 1", "ja": "t-SNE Dimension 1", "zh_CN": "t-SNE 维度 1", "zh_TW": "t-SNE 維度 1", "es": "t-SNE Dimensión 1"},
    "tsne_dim2":       {"en": "t-SNE Dimension 2", "ja": "t-SNE Dimension 2", "zh_CN": "t-SNE 维度 2", "zh_TW": "t-SNE 維度 2", "es": "t-SNE Dimensión 2"},
    "tsne_internal_title": {"en": "t-SNE Visualization", "ja": "t-SNE Visualization", "zh_CN": "t-SNE Visualization", "zh_TW": "t-SNE Visualization", "es": "t-SNE Visualization"},
    "corr_heatmap_title": {"en": "#### 🏘️ Sample Correlation Heatmap", "ja": "#### 🏘️ サンプル間相関ヒートマップ", "zh_CN": "#### 🏘️ 样本相关性热图", "zh_TW": "#### 🏘️ 樣本相關性熱圖", "es": "#### 🏘️ Mapa de calor de correlación entre muestras"},
    "pearson_corr_title": {"en": "Sample-to-Sample Pearson Correlation", "ja": "サンプル間ピアソン相関係数", "zh_CN": "样本间皮尔逊相关性", "zh_TW": "樣本間皮爾遜相關性", "es": "Correlación de Pearson entre muestras"},
    "enrich_err":      {"en": "Enrichment analysis error", "ja": "エンリッチメント解析エラー", "zh_CN": "富集分析错误", "zh_TW": "富集分析錯誤", "es": "Error de análisis de enriquecimiento"},
    "pipeline_desc":   {"en": "1. **Preprocessing**: Low-count gene filtering (min sum 10), log1p transformation.\n2. **DEG**: PyDESeq2 (Wald test), BH adjustment.\n3. **Enrichment**: GSEApy (Over-representation analysis & Preranked GSEA).\n4. **TF Activity**: decoupleR (ULM/MLM) using CollecTRI/DoRothEA.\n5. **PPI**: STRING API (Functional protein-protein network).\n6. **Deconvolution**: Nu-SVR based cell type proportion estimation.", 
                          "ja": "1. **前処理**: 低発現遺伝子のフィルタリング、log1p 変換を実施。\n2. **DEG解析**: PyDESeq2 (Wald test) を使用。多重比較補正 (BH) を適用。\n3. **濃縮解析**: GSEApy による ORA および Preranked GSEA 解析。\n4. **TF活性推定**: decoupleR を CollecTRI / DoRothEA データベースと併用。\n5. **タンパク質網**: STRING API を介した生物学的ネットワーク解析。\n6. **細胞分画**: Nu-SVR (SVR) に基づく細胞種比率の推定。",
                          "zh_CN": "1. **预处理**：过滤低计数基因（最小总和 10），log1p 转换。\n2. **DEG**：PyDESeq2（Wald 检验），BH 校正。\n3. **富集**：GSEApy（过表达分析和预排序 GSEA）。\n4. **TF 活性**：使用 CollecTRI/DoRothEA 的 decoupleR (ULM/MLM)。\n5. **PPI**：STRING API（功能性蛋白-蛋白网络）。\n6. **反卷积**：基于 Nu-SVR 的细胞类型比例估算。",
                          "zh_TW": "1. **預處理**：過濾低計數基因（最小總和 10），log1p 轉換。\n2. **DEG**：PyDESeq2（Wald 檢驗），BH 校正。\n3. **富集**：GSEApy（過表達分析和預排序 GSEA）。\n4. **TF 活性**：使用 CollecTRI/DoRothEA 的 decoupleR (ULM/MLM)。\n5. **PPI**：STRING API（功能性蛋白-蛋白網路）。\n6. **反捲積**：基於 Nu-SVR 的細胞類型比例估算。",
                          "es": "1. **Preprocesamiento**: Filtrado de genes (suma mín. 10), transformación log1p.\n2. **DEG**: PyDESeq2 (prueba de Wald), ajuste BH.\n3. **Enriquecimiento**: GSEApy (ORA y GSEA preordenado).\n4. **Actividad TF**: decoupleR (ULM/MLM) usando CollecTRI/DoRothEA.\n5. **PPI**: API STRING (red funcional proteína-proteína).\n6. **Deconvolución**: Estimación de proporciones celulares basada en Nu-SVR."},
    "footer_msg":      {"en": "🧬 **Bulk RNA-seq Analyzer** — Powered by PyDESeq2, GSEApy, STRING-DB & scikit-learn  \nBuilt with ❤️ using Streamlit", 
                          "ja": "🧬 **Bulk RNA-seq Analyzer** — PyDESeq2, GSEApy, STRING-DB, scikit-learn を使用  \nBuilt with ❤️ using Streamlit",
                          "zh_CN": "🧬 **Bulk RNA-seq Analyzer** — 由 PyDESeq2, GSEApy, STRING-DB & scikit-learn 提供支持  \n使用 Streamlit 构建 ❤️",
                          "zh_TW": "🧬 **Bulk RNA-seq Analyzer** — 由 PyDESeq2, GSEApy, STRING-DB & scikit-learn 提供支持  \n使用 Streamlit 構建 ❤️",
                          "es": "🧬 **Bulk RNA-seq Analyzer** — Desarrollado por PyDESeq2, GSEApy, STRING-DB & scikit-learn  \nConstruido con ❤️ usando Streamlit"},

    "gsea_running":    {"en": "Running Preranked GSEA...", "ja": "Preranked GSEA を実行中...", "zh_CN": "正在运行预排序GSEA...", "zh_TW": "正在執行預排序GSEA...", "es": "Ejecutando GSEA preordenado..."},
    "nes_barplot_title": {"en": "#### 📊 Top Pathways NES Barplot", "ja": "#### 📊 パスウェイ濃縮スコア (NES)", "zh_CN": "#### 📊 通路富集得分 (NES)", "zh_TW": "#### 📊 通路富集得分 (NES)", "es": "#### 📊 Gráfico de barras NES"},
    "nes_label":       {"en": "NES", "ja": "NES", "zh_CN": "NES", "zh_TW": "NES", "es": "NES"},
    "nes_barplot_internal_title": {"en": "Top 10 Up/Down Regulated Pathways (GSEA)", "ja": "上位10個の活性化・抑制パスウェイ (GSEA)", "zh_CN": "前10个上调/下调通路 (GSEA)", "zh_TW": "前10個上調/下調通路 (GSEA)", "es": "Top 10 rutas activadas/inhibidas (GSEA)"},
    "gene_search_title": {"en": "🔍 Quick Gene Search", "ja": "🔍 遺伝子クイック検索", "zh_CN": "🔍 基因快速搜索", "zh_TW": "🔍 基因快速搜索", "es": "🔍 Búsqueda rápida de genes"},
    "gene_search_placeholder": {"en": "Enter gene symbol (e.g. Trpv1)", "ja": "遺伝子名を入力 (例: Trpv1)", "zh_CN": "输入基因符号 (如 Trpv1)", "zh_TW": "輸入基因符號 (如 Trpv1)", "es": "Ingrese el símbolo del gen (p. ej., Trpv1)"},
    "gene_not_found": {"en": "Gene not found in dataset", "ja": "データセット内に遺伝子が見つかりません", "zh_CN": "数据集中未找到基因", "zh_TW": "數據集中未找到基因", "es": "Gen no encontrado en el conjunto de datos"},
    "exp_plot_title": {"en": "Expression Plot", "ja": "発現量プロット", "zh_CN": "表达图", "zh_TW": "表達圖", "es": "Gráfico de expresión"},
    "volcano_highlight": {"en": "Highlight in Volcano Plot", "ja": "Volcanoプロットでの位置", "zh_CN": "在火山图中突出显示", "zh_TW": "在火山圖中突出顯示", "es": "Resaltar en el gráfico de Volcán"},
    "pubmed_link":   {"en": "Search in PubMed", "ja": "PubMedで検索", "zh_CN": "在 PubMed 中搜索", "zh_TW": "在 PubMed 中搜索", "es": "Buscar en PubMed"},
    "logfc_threshold": {"en": "log2FC threshold", "ja": "log2FC 閾値", "zh_CN": "log2FC 阈值", "zh_TW": "log2FC 閾值", "es": "Umbral de log2FC"},
    "search_btn": {"en": "Search", "ja": "検索実行", "zh_CN": "搜索", "zh_TW": "搜尋", "es": "Buscar"},
    "pval_threshold": {"en": "padj threshold (adjusted p-value)", "ja": "padj閾値（補正後p値）", "zh_CN": "p-value 阈值", "zh_TW": "p-value 閾值", "es": "Umbral de valor p"},
    "heatmap_n_genes": {"en": "Number of genes in heatmap", "ja": "ヒートマップに表示する遺伝子数", "zh_CN": "热图中的基因数量", "zh_TW": "熱圖中的基因數量", "es": "Número de genes en el mapa de calor"},
    "dl_all_zip":    {"en": "📦 Download All Results (ZIP)", "ja": "📦 すべての結果を保存 (ZIP)", "zh_CN": "📦 下载所有结果 (ZIP)", "zh_TW": "📦 下載所有結果 (ZIP)", "es": "📦 Descargar todos los resultados (ZIP)"},
    "local_save_header": {"en": "📍 Local Save (Experimental)", "ja": "📍 ローカル保存 (PC直接)", "zh_CN": "📍 本地保存", "zh_TW": "📍 本地保存", "es": "📍 Guardar localmente"},
    "local_save_path": {"en": "Destination Folder Path", "ja": "保存先フォルダの絶対パス", "zh_CN": "目标文件夹路径", "zh_TW": "目標資料夾路徑", "es": "Ruta de la carpeta de destino"},
    "local_save_btn": {"en": "🚀 Save All to Local Folder", "ja": "🚀 フォルダに一括保存", "zh_CN": "🚀 保存到本地文件夹", "zh_TW": "🚀 保存到本地資料夾", "es": "🚀 Guardar todo en carpeta local"},
    "save_success": {"en": "✅ Successfully saved to: {path}", "ja": "✅ 保存が完了しました: {path}", "zh_CN": "✅ 成功保存到: {path}", "zh_TW": "✅ 成功保存到: {path}", "es": "✅ Guardado exitosamente en: {path}"},
    "save_error": {"en": "❌ Invalid Directory: {path}", "ja": "❌ フォルダが見つかりません: {path}", "zh_CN": "❌ 目录无效: {path}", "zh_TW": "❌ 目錄無效: {path}", "es": "❌ Directorio inválido: {path}"},
    "notebook_title": {"en": "📓 Analysis Notebook", "ja": "📓 解析ノートブック", "zh_CN": "📓 分析笔记本", "zh_TW": "📓 分析筆記本", "es": "📓 Cuaderno de análisis"},
    "notebook_desc":  {"en": "Automatic log of your analysis steps and parameters.", "ja": "解析のステップとパラメータを自動的に記録します。", "zh_CN": "自动记录您的分析步骤和参数。", "zh_TW": "自動記録您的分析步驟和參數。", "es": "Registro automático de sus pasos y parámetros de análisis."},
    "dl_notebook":   {"en": "📥 Download Notebook (.md)", "ja": "📥 ノートブックを保存 (.md)", "zh_CN": "📥 下载笔记本 (.md)", "zh_TW": "📥 下載筆記本 (.md)", "es": "📥 Descargar cuaderno (.md)"},
    "ai_helper_title": {"en": "🤖 AI Analysis Helper", "ja": "🤖 AI 解析アシスタント", "zh_CN": "🤖 AI 分析助手", "zh_TW": "🤖 AI 分析助手", "es": "🤖 Asistente de análisis de IA"},
    "ai_helper_enable": {"en": "Enable AI Helper", "ja": "AIアシスタントを有効化", "zh_CN": "启用 AI 助手", "zh_TW": "啟用 AI 助手", "es": "Habilitar asistente de IA"},
    "ai_helper_placeholder": {"en": "Ask me about your results...", "ja": "解析結果について質問してください...", "zh_CN": "询问有关您的结果的问题...", "zh_TW": "詢問有關您的結果的問題...", "es": "Preguntame sobre tus resultados..."},
    "custom_gene_list": {"en": "Custom Gene List", "ja": "カスタム遺伝子リスト", "zh_CN": "自定义基因列表", "zh_TW": "自定義基因列表", "es": "Lista de genes personalizada"},
    "pub_fig_title": {"en": "📝 Publication Figure Builder", "ja": "📝 論文用マルチパネル図の作成", "zh_CN": "📝 出版图表生成器", "zh_TW": "📝 出版圖表生成器", "es": "📝 Creador de figuras para publicación"},
    "gen_pub_fig":   {"en": "🚀 Generate Publication Figure", "ja": "🚀 論文用図面セットを生成", "zh_CN": "🚀 生成出版图表", "zh_TW": "🚀 生成出版圖表", "es": "🚀 Generar figura de publicación"},

    "tf_running":      {"en": "Estimates TF Activities using {method}...", "ja": "{method} を使用して転写因子活性を推定中...", "zh_CN": "正在使用 {method} 推断转录因子活性...", "zh_TW": "正在使用 {method} 推斷轉錄因子活性...", "es": "Estimando actividades TF usando {method}..."},








}

LANGUAGE_OPTIONS = {
    "English":              "en",
    "日本語":               "ja",
    "中文 (简体)":          "zh_CN",
    "中文 (繁體)":          "zh_TW",
    "Español":              "es",
}

def t(key: str, lang: str, **kwargs) -> str:
    """Return translated string for given key and language code."""
    entry = TRANSLATIONS.get(key, {})
    text = entry.get(lang, entry.get("en", f"[{key}]"))
    if kwargs:
        try:
            text = text.format(**kwargs)
        except (KeyError, ValueError):
            pass
    return text


# English source strings used by the current Streamlit UI.  The original
# translation table above is key-based; the current application also contains
# a large amount of newer UI that was added as English/Japanese literals.  The
# source-string adapter lets that UI migrate incrementally without duplicating
# translations that already exist in TRANSLATIONS.
try:
    from i18n_extra import UI_PREFIX_TRANSLATIONS, UI_TRANSLATIONS
except ImportError:  # Keep the core module usable when copied on its own.
    UI_TRANSLATIONS = {}
    UI_PREFIX_TRANSLATIONS = {}

try:
    from i18n_ja import JA_UI_FALLBACK
except ImportError:  # optional Japanese fallback table
    JA_UI_FALLBACK = {}

SUPPORTED_LANGUAGES = ("en", "ja", "zh_CN", "zh_TW", "es")
_ENGLISH_TRANSLATIONS = {
    entry["en"]: entry
    for entry in TRANSLATIONS.values()
    if isinstance(entry, dict) and "en" in entry
}


def ui(en, lang: str, ja=None, **kwargs):
    """Translate a current UI source string.

    ``en`` is the stable message id.  ``ja`` is accepted while migrating old
    inline English/Japanese branches and is also a safe Japanese fallback.
    New Chinese and Spanish text must live in ``UI_TRANSLATIONS`` so missing
    translations can be found by the validation script.
    """
    if isinstance(en, (list, tuple)):
        japanese_items = ja if isinstance(ja, (list, tuple)) else [None] * len(en)
        translated = [
            ui(item, lang, japanese_items[index] if index < len(japanese_items) else None, **kwargs)
            for index, item in enumerate(en)
        ]
        return type(en)(translated)

    entry = UI_TRANSLATIONS.get(en) or _ENGLISH_TRANSLATIONS.get(en)
    if entry is None:
        stripped = en.lstrip()
        entry = next(
            (value for prefix, value in UI_PREFIX_TRANSLATIONS.items() if stripped.startswith(prefix)),
            None,
        )
    if lang == "en":
        text = en
    elif entry:
        text = entry.get(lang) or entry.get("en", en)
    elif lang == "ja" and ja is not None:
        text = ja
    elif lang == "ja" and en in JA_UI_FALLBACK:
        text = JA_UI_FALLBACK[en]
    else:
        text = en
    if text == "__SOURCE__":
        text = en
    if kwargs:
        try:
            text = text.format(**kwargs)
        except (KeyError, ValueError, IndexError):
            pass
    return text


def validate_catalogs() -> list[str]:
    """Return human-readable translation catalog problems."""
    import string

    errors: list[str] = []
    formatter = string.Formatter()
    catalogs = [
        ("TRANSLATIONS", TRANSLATIONS),
        ("UI_TRANSLATIONS", UI_TRANSLATIONS),
        ("UI_PREFIX_TRANSLATIONS", UI_PREFIX_TRANSLATIONS),
    ]
    for catalog_name, catalog in catalogs:
        for key, entry in catalog.items():
            missing = [code for code in SUPPORTED_LANGUAGES if code not in entry]
            if missing:
                errors.append(f"{catalog_name}.{key}: missing {', '.join(missing)}")
                continue
            expected = {name for _, name, _, _ in formatter.parse(entry["en"]) if name}
            for code in SUPPORTED_LANGUAGES[1:]:
                actual = {name for _, name, _, _ in formatter.parse(entry[code]) if name}
                if actual != expected:
                    errors.append(
                        f"{catalog_name}.{key}.{code}: placeholders {sorted(actual)} "
                        f"!= English {sorted(expected)}"
                    )
    return errors
