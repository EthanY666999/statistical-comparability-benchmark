# 统计比较的证据与相关工作

## 研究问题

给定两条能分别复核的官方统计数值及其出处，模型能否判断证据支持哪一种明确的下游运算或结论？例如，算出两个发布值相差多少个百分点，与断言该差值代表同一统计口径下的变化，是两件需要分别验证的事。若原口径不支持所请求的结论，模型需要找到资料中可复核的修复办法，或指出哪项必要证据缺失。统计机构已将跨时间、跨地域比较列为独立的数据质量问题，并提醒要考虑所测概念、覆盖人群和测量方法。[加拿大统计局时序可比性指引 §5](https://www150.statcan.gc.ca/n1/pub/19-20-0001/192000012026004-eng.htm) · [OECD 统计质量框架](https://www.oecd.org/content/dam/oecd/en/publications/reports/2026/11/oecd-statistics-and-data-quality-assurance-framework_e4f27fd1/1d7d2416-en.pdf#page=32)

## 近邻研究及交集

| 研究 | 已有贡献与本题边界 |
| --- | --- |
| FRED-SemBench，FinNLP 2026 workshop | 以 200 个经过选择的 FRED 概念问题评测是否选对序列、转换、单位和时间口径，并检查覆盖、澄清和拒答。公开数据含版本、原始观测和推导。这是最接近的官方统计数据先例。候选题要把给定、各自正确的两个数值固定下来，研究证据能否支持明确的跨数值推断，以及能否找到可执行的同口径替代。 [论文](https://aclanthology.org/2026.finnlp-1.19/) · [数据](https://huggingface.co/datasets/wangjinh/FRED-SemBench/viewer) |
| AI4OfficialStats，CRAN 2026 工具 | v0.2.0 提供连接器、结构化统计声明审计、拒绝关键错误的规则，以及 24 个不依赖具体现行观测的测试场景。包内 `statistical_minimal_pairs()` 围绕一条参考统计生成六种问法配对，包括分母、时期、单位变换和溯源。SCB 在真实统计产品上保持提案字面一致，通过替换一个摘录检验是否能区分已证明不相容和仍不可判定，同时检测无关摘录是否引起错误改判。 [包与发布记录](https://cran.r-project.org/package=AI4OfficialStats) · [v0.2.0 源码与测试数据](https://cran.r-project.org/src/contrib/AI4OfficialStats_0.2.0.tar.gz) |
| StatFormBench，EMNLP 2026 主会 | 用 629 道教材样本和 384 道数据科学案例库样本评估问题类型分类和变量角色抽取，涵盖 85 个细分类、14 款模型。教材题经两轮统计专家审查并处理分歧，案例题逐题由统计专家核对。其数据供应方提供案例报告、数据和参考代码。本项目的输入已明确给出统计提案，检验发布口径和有限证据是否足以支持该提案与修正。 [原文，第 3、4 节](https://aclanthology.org/2026.emnlp-main.1844.pdf) |
| Read the Paper, Write the Code；From Disclosure to Evaluability，EMNLP 2026 主会 | 前者对 48 篇经过人工复现核对的社会科学论文，在隔离条件下从方法文字和数据复算，对比到单元格级结果，识别信息缺失与模型错误。后者在企业气候披露中提取可量化程度、行动和组织覆盖，分析报告是否足以支持评估。两项工作分别验证执行与信息是否充足的价值，可作为本项目限定官方统计口径诊断范围的参照。 [复算论文](https://aclanthology.org/2026.emnlp-main.433/) · [披露论文](https://aclanthology.org/2026.emnlp-main.766/) |
| The Benchmark Is Not the Construct，EMNLP 2026 Findings | 将固定配置的抽样区间和改变评测配置后的结果变化区分开，讨论在所测构念内验证扰动并配对报告。对应到 SCB，保留标签的改写和摘录替换用于稳定性，改变参考标签的摘录用于敏感性，同题改判与跨统计产品迁移分开。 [原文，第 2、4、6 节](https://aclanthology.org/2026.findings-emnlp.1992.pdf) |
| TSVer，EMNLP 2025 主会；QuanTemp，SIGIR 2024 主会 | TSVer 用 304 条真实声明和 400 条时间序列，标注相关时间范围、结论与证据理由。QuanTemp 已覆盖比较、统计、区间和时间型数值声明。两者直接限制了对“第一次做数值比较核验”或“第一次做时间序列证据定位”的主张。需要区分对数值运算结果的核验与对统计方法是否允许该运算承担声明含义的核验。 [TSVer](https://aclanthology.org/2025.emnlp-main.1519/) · [QuanTemp](https://doi.org/10.1145/3626772.3657874) |
| Beyond Fabrication，2026 年 10 月预印本 | 人工标注 256 条数值声明，发现约五分之四不受支持的声明引用了可在原始产物中找到、却属于别的实验、指标或 run 的值。用数值干扰项和上下文确定性规则做溯源验证。保留相同数字、替换其指向对象已有直接先例。 [论文](https://arxiv.org/abs/2610.38691) |
| FEVEROUS，2021；TabFact，2020；CompTab，ACL 2026 主会 | FEVEROUS 已有表格单元格证据和支持、反驳、证据不足标签。TabFact 把自然语言声明与给定表格进行事实核验，CompTab 评测真实不规则表格及复杂问答。精确单元格引用和三分类适合作为可复现评测设计。 [FEVEROUS](https://arxiv.org/abs/2106.05707) · [TabFact](https://arxiv.org/abs/1909.02164) · [CompTab](https://aclanthology.org/2026.acl-long.1279/) |
| DeepFact 与 ConfRAG，ACL 2026 主会 | DeepFact 用专家复核来维护深度调研报告声明与证据，ConfRAG 给定真实网页段落，评估能否聚合并说明互相冲突的观点。固定可复核材料和人工审计已有主会先例。候选题中的两个来源可以同时正确，争议来自能否按同一口径把它们放进同一个明确命题。 [DeepFact](https://aclanthology.org/2026.acl-long.1586/) · [ConfRAG](https://aclanthology.org/2026.acl-long.11/) |
| NumHall，IJCNLP-AACL 2026；Stale-Document Poisoning，2026 年 9 月预印本 | NumHall 在合成问答的检索条件中移除含答案的三元组，测近似数字干扰项。Stale-Document Poisoning 用带时间戳的官方来源，检验相同证据在不同评估日期是否适用。证据缺失、可适用日期和控制变量对照都有明确先例。 [NumHall](https://aclanthology.org/2026.aacl-long.119/) · [Stale-Document Poisoning](https://arxiv.org/abs/2609.31342) |
| Beyond Hallucinated References，2026 年 12 月预印本；Evaluating and Guarding Citation Faithfulness，2026 年 7 月预印本 | 核查真实引文是否支持声明及建模拒判都有近邻。前者比较 RAG 和工具式 RAG，并将区分检索和解释能力的 oracle 证据实验留为后续工作。候选题应报告有充分方法材料时的推断，以及材料不足时的拒判。 [引文声明验证](https://arxiv.org/abs/2612.14537) · [引文忠实度](https://arxiv.org/abs/2607.20527) |
| DPDisc，AACL 2026 Findings | IBM Research 等作者把开放域和金融表文问答转换成 13,076 条带溯源的数据产品发现任务，评估从异构语料检索一组相关表和段落。SCB 的闭卷任务位于检索之后，提供统计值和方法摘录，要求验证具体比较及修正。两项工作可分别诊断数据查找和统计使用错误。 [论文](https://aclanthology.org/2026.findings-aacl.247/) · [IBM Research](https://research.ibm.com/publications/dpdisc-from-factoid-questions-to-data-product-requests-for-open-world-data-product-discovery-over-tables-and-text) |

## 可检验的区分点

- **用运算和结论定义可比性。** 对每题标注精确声明，比如“两个公布百分比在算术上相差多少”或“同口径失业率相差多少”。两条局部引用可以都是正确的。分开判定数值溯源、口径是否满足该声明、和计算结果。只有当证据包含同口径且数值与声明冲突时，才把结论标为反驳。只有不相容引文、缺少同口径结果或缺少方法说明时，标注具体缺项和证据范围。
- **让修复成为有判定标准的第二问。** 例如从同一发布中换用官方调和序列，选择人口边界一致的对照期，用指定转换口径重新计算，或把表述缩小到确实有数据支持的范围。只有定义、桥接方法及所需数值都能被引用时，接受数值修复。为每项修复注明是否保留原声明的意思。没有桥接证据时保留拒答。允许多个统计上等效、经独立复核的修复。
- **实际评测验证分离是否有价值。** 以官方文档或发布产品族为分组单位，避免把同一表的行当成独立证据。比较算术或数字匹配基线、相同模型读原始证据、和额外给出已定位的方法学锚点三种条件。报告两操作数均正确时的结论错判率、错误认可率、正确修复率，并分别检查数值出处与方法学出处。固定查询并替换一条证据只用于诊断。若模型普遍已能区分，或跨来源的误差不能重现，作为实证结果报告。

以上是检索至 2026 年 12 月 13 日得到的候选区分点。现有文献已覆盖数值查找、引文忠实度、三分类、同值干扰项、最小问法配对、时效及拒答。能否形成独立贡献取决于是否能从多种真实统计方法中得到可靠标注，并实证说明局部准确率无法解释比较结论的错误。各模型结果须伴随接口、题序、提示、解析规则及运行失败；评估框架和给定证据也应纳入版本记录。 [EvalSpec 预印本](https://arxiv.org/abs/2612.11906)

## 可用于试做的官方材料

| 数据产品 | 适合取证的实际规则和对应数据 |
| --- | --- |
| 美国 Census ACS | 官方以 1 年对 1 年、非重叠 5 年对 5 年为比较条件。2026 培训稿的例子给出 2020–2024 与 2015–2019 的平均家庭规模，以及显著性判断。可用匹配期长、非重叠的官方数据作为修复，或利用公布的误差边界区分描述性差值与统计显著性。 [按年比较指南](https://www.census.gov/programs-surveys/acs/guidance/comparing-acs-data/2024.html) · [2026 培训实算](https://www2.census.gov/about/training-workshops/2026/2026-03-11-using-acs-estimates-margins-of-error-transcript.pdf#page=13) · [CP05 官方数据](https://data.census.gov/table/ACSCP1Y2024.CP05) |
| 加拿大 Statistics Canada 和美国 BLS 劳动力统计 | 加拿大原发布与按美国概念调和的数字并存，官方方法包含年龄范围等差异。可要求给出不变的加拿大、美国原发布数，同时定位官方调和后的加拿大数及其方法。不要把差异简化为单位转换。 [发布示例](https://www150.statcan.gc.ca/n1/daily-quotidien/250711/dq250711a-eng.htm) · [加拿大调和方法](https://www150.statcan.gc.ca/n1/pub/75-001-x/2009103/article/10822-eng.htm) · [BLS 逐国定义说明](https://www.bls.gov/fls/notes.htm) |
| ONS 英国国民账户 | Q3 2026 正式发布同一时期的现价和链式数量口径数据。Blue Book 2026 和修订政策解释修订、参考年和链式数量变化。根据题意区分真实产出变化、现价变化和旧版报告复现，不能把这些问题共用一个答案。 [Q3 发布和表格](https://www.ons.gov.uk/economy/grossdomesticproductgdp/bulletins/gdpfirstquarterlyestimateuk/julytoseptember2026) · [Blue Book 2026](https://www.ons.gov.uk/economy/grossdomesticproductgdp/articles/bluebook2026impactongdpandmaincomponents/2026-08-20) · [修订政策](https://www.ons.gov.uk/methodology/methodologytopicsandstatisticalconcepts/revisions/revisionspoliciesforeconomicstatistics/nationalaccountsrevisionspolicyupdateddecember2017) |
| OECD 医疗卫生支出 | 2026 欧洲版说明 GDP 与 GNI 对特定国家的解释不同，并明确图表用 GDP 作国际可比口径。另一组出版资料用医疗卫生购买力平价从支出差异中去除价格因素。可据具体问题区分经济占比、每人支出和实际服务量，保留各图表的定义与数据出处。 [卫生支出占 GDP](https://www.oecd.org/en/publications/health-at-a-glance-europe-2026_64707ff8-en/full-report/health-expenditure-in-relation-to-gdp_974f2aa1.html) · [医疗卫生价格与服务量](https://www.oecd.org/en/publications/health-at-a-glance-2025_8f9e3f98-en/full-report/prices-in-the-health-sector_962656ec.html) |
