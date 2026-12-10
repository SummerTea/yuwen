//go:build integration

package query_test

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/SummerTea/yuwen/query"
	"github.com/SummerTea/yuwen/query/fts5"
	"github.com/SummerTea/yuwen/query/pg"
	"github.com/SummerTea/yuwen/score"
)

// ============================================================================
// Part 1: Deep Tokenization Parity — Go yuwen vs Live Python RAGFlow (200+ samples)
// ============================================================================

type tokSample struct {
	category string
	text     string
}

func deepTokenizationSamples() []tokSample {
	var samples []tokSample
	add := func(cat string, texts ...string) {
		for _, tx := range texts {
			samples = append(samples, tokSample{category: cat, text: tx})
		}
	}

	// 1. Long Chinese paragraphs (legal, finance, medical, tech, gov, HR) — 25 samples
	add("long_zh_paragraph",
		"中华人民共和国刑法第四十四条规定，拘役的刑期，从判决执行之日起计算；判决执行以前先行羁押的，羁押一日折抵刑期一日。被判处拘役的犯罪分子，由公安机关就近执行，在执行期间每月可以回家一天至两天。",
		"根据中华人民共和国民法典第一千一百九十八条规定，宾馆、商场、银行、车站、机场、体育场馆、娱乐场所等经营场所、公共场所的经营者、管理者或者群众性活动的组织者，未尽到安全保障义务，造成他人损害的，应当承担侵权责任。",
		"报告期内，公司实现营业总收入186.42亿元，同比增长14.85%；实现归属于上市公司股东的净利润23.17亿元，同比增长18.62%；扣除非经常性损益后的净利润为21.90亿元，经营活动产生的现金流量净额同比提升9.4%。",
		"2型糖尿病患者长期口服盐酸二甲双胍缓释片时，应定期监测肾功能及维生素B12水平。对于估算肾小球滤过率低于每分钟45毫升的患者，临床医生应当谨慎评估剂量调整方案，避免诱发乳酸酸中毒等严重不良反应。",
		"国务院国有资产监督管理委员会近日印发关于进一步加强中央企业内部审计监督与风险防控体系建设的指导意见，要求各集团公司完善董事会审计委员会运行机制，推动审计整改成果转化为企业治理效能。",
		"在分布式向量数据库架构设计中，混合检索通常结合稠密向量近似最近邻索引与倒排全文检索，通过倒数排名融合算法对两路召回候选集进行无量纲重排，从而兼顾语义泛化能力与专有名词精确匹配精度。",
		"正式员工入职满一年后享受带薪年休假，累计工作已满一年不满十年的年休假五天，已满十年不满二十年的年休假十天，已满二十年的年休假十五天。确因工作需要不能安排年休假的，经职工本人同意后按日工资收入的百分之三百支付报酬。",
		"新能源汽车动力电池热管理系统需要在低温环境下实现电芯快速预热，并在高温高倍率快充工况下通过液冷板与热泵空调协同散热，确保电池包单体电芯温差控制在三摄氏度以内以延长循环寿命。",
		"本次招标项目采购高端多工位五轴联动数控加工中心十二台，要求主轴最高转速不低于每分钟两万转，重复定位精度达到微米级标准，并提供三年全生命周期预防性维护与备件供应保障服务。",
		"网络安全等级保护基本要求明确规定，第三级及以上信息系统应当部署入侵检测、日志审计与数据加密传输机制，关键业务数据需建立同城双活与异地容灾备份策略，定期开展应急演练与渗透测试。",
		"随着大语言模型推理成本持续下降，企业级知识库问答系统正从单轮静态检索演进为多跳代理式检索，结合查询改写、文档结构化分块与细粒度引用溯源，大幅降低复杂业务场景下的幻觉风险。",
		"海关总署数据显示，今年前三季度我国跨境电商进出口总额保持稳健增长，其中机电产品、光伏组件与智能家居设备出口增速领先，海外仓本地化履约能力成为外贸企业核心竞争力。",
		"急性心肌梗死患者发病后应在黄金救治时间窗内尽快完成心电图检查与心肌肌钙蛋白检测，符合适应证者优先实施经皮冠状动脉介入治疗，术后需规范开展双联抗血小板治疗与心脏康复管理。",
		"在微服务治理实践中，服务网格通过边车代理接管东西向流量，实现零侵入式的熔断限流、灰度发布、链路追踪与双向传输层加密，但同时也带来了额外的内存开销与网络转发延迟。",
		"上市公司发生重大资产重组、对外担保、关联交易或涉及重大诉讼仲裁事项时，应当严格按照证券交易所信息披露规则在规定期限内履行临时公告义务，保障中小投资者合法知情权。",
		"高校人工智能学院围绕机器学习基础理论、自然语言处理、计算机视觉与具身智能四大方向建设跨学科实验平台，推动产学研深度融合，培养具备工程落地能力的复合型科研人才。",
		"城市轨道交通信号系统采用基于通信的列车自动控制技术，通过轨旁区域控制器与车载控制器实时双向通信，动态计算移动闭塞安全防护距离，在保障行车安全前提下显著缩短发车间隔。",
		"冷链物流企业在生鲜农产品跨省运输过程中，需依托物联网温湿度传感器与冷库自动化分拣设备，建立从产地预冷、干线冷藏运输到末端即时配送的全程不断链品质追溯体系。",
		"商业银行在开展普惠小微企业信贷审批时，逐步引入工商税务、电力能耗、发票流水与供应链应收账款等多维替代数据，构建自动化反欺诈与信用评分模型以降低人工尽调成本。",
		"知识产权法院审理发明专利侵权纠纷案件时，通常围绕权利要求书的字面含义与等同原则展开技术特征比对，并结合现有技术抗辩与侵权获利审计报告综合确定法定赔偿数额。",
		"海洋风电项目建设面临强台风、高盐雾腐蚀与复杂海底地质条件挑战，工程团队采用大直径单桩基础与抗台风型大容量风电机组，并配套建设柔性直流海上升压站提升远海输电效率。",
		"在工业互联网预测性维护场景中，边缘计算网关以高频采样率采集旋转机械振动频谱与轴承温度信号，利用轻量化时序异常检测模型提前数周预警设备潜在故障，减少非计划停机损失。",
		"消费者通过网络购物平台购买商品享有七日无理由退货权利，但消费者定作的、鲜活易腐的、在线下载或者消费者拆封的音像制品与计算机软件等数字化商品除外，平台应明示退换货规则。",
		"青藏高原生态保护法强调坚持生态保护第一、自然恢复为主的方针，统筹推进冰川雪山、江河源头、高寒草甸与湿地系统治理，严格限制在生态保护红线区域内开展高污染矿产资源开发活动。",
		"现代农业示范园区通过无人机多光谱遥感监测农作物长势与病虫害分布，联动智能水肥一体化滴灌系统实施变量施肥施药，在提升粮食单产的同时有效降低农业面源污染排放。",
	)

	// 2. Mixed ZH+EN tech QA & ops logs — 25 samples
	add("mixed_zh_en_tech",
		"请问如何配置PostgreSQL 18的pgvector HNSW索引参数ef_construction和m？",
		"Kubernetes Pod频繁出现CrashLoopBackOff且退出码为OOMKilled (Exit Code 137)怎么排查？",
		"Go 1.22使用cgo链接C++静态库时出现duplicate library -lstdc++警告如何消除",
		"SQLite FTS5的bm25()函数权重顺序和PostgreSQL ts_rank的D/C/B/A数组顺序有什么区别",
		"Elasticsearch query_string里的minimum_should_match设为60%时与PG分组计数如何对齐",
		"Redis Cluster在slot迁移期间报MOVED和ASK重定向错误，客户端连接池该如何处理",
		"使用Docker Compose部署Nginx反向代理gRPC服务时出现HTTP/2 502 Bad Gateway",
		"PyTorch训练LLM时开启BF16混合精度与FlashAttention-2显存仍然OOM怎么办",
		"Kafka Consumer Group频繁触发Rebalance，max.poll.interval.ms和session.timeout.ms怎么调优",
		"Spring Boot 3.2升级后Hibernate 6生成的SQL在MySQL 8.0上走不到联合索引",
		"React 19搭配TypeScript 5.5编译报错TS2322，Server Component和Client Component边界怎么划",
		"Prometheus抓取Node Exporter指标超时，scrape_interval与evaluation_interval如何配合",
		"Linux内核参数net.core.somaxconn和tcp_tw_reuse在高并发短连接场景下的最佳配置",
		"GitLab CI/CD runner在macOS M1 Pro上构建arm64镜像时卡在apt-get update",
		"ClickHouse ReplacingMergeTree表执行FINAL查询性能急剧下降的替代优化方案",
		"OpenTelemetry Trace Context在Go HTTP中间件与RabbitMQ消息头之间如何透传",
		"AWS S3开启SSE-KMS加密后预签名URL报SignatureDoesNotMatch错误的原因分析",
		"Rust异步运行时Tokio里spawn_blocking与普通async task混用导致死锁排查记录",
		"GraphQL Federation网关聚合多个Subgraph时出现N+1查询问题，DataLoader怎么接入",
		"Terraform plan提示force replacement销毁生产环境RDS实例，如何用moved块安全重构",
		"WebAssembly模块在浏览器主线程加载超过4MB触发CompileError怎么改异步流式编译",
		"Nginx配置TLS 1.3与OCSP Stapling后iOS Safari仍提示证书链不完整",
		"Apache Flink Checkpoint在RocksDB状态后端下频繁超时，如何排查反压Backpressure",
		"PostgreSQL VACUUM FULL锁表导致业务写入阻塞，pg_repack在线表重组操作步骤",
		"使用CloudWeGo Eino构建多Agent工作流时，Tool Calling流式输出中断怎么重试",
	)

	// 3. Numbers, decimals, percentages, dates, currency, units, versions — 25 samples
	add("numbers_units_versions",
		"2025年第一季度营收12.5亿元同比增长18.6%环比下降3.2%",
		"iPhone15ProMax 256GB售价9999元，华为Mate60Pro 512GB售价6999元",
		"血压测量值为135/85mmHg，空腹血糖6.8mmol/L，糖化血红蛋白HbA1c为7.2%",
		"固件版本从v2.14.0-rc.1升级至v2.15.3后，P99延迟从48.5ms降至12.3ms",
		"合同总金额为RMB 1,280,500.00元（含税率13%增值税专用发票），付款周期T+30天",
		"服务器配置：64核CPU、256GB DDR5内存、4×3.84TB NVMe SSD、双口25GbE网卡",
		"2026-12-10 17:30:00 UTC+08:00 触发告警，磁盘使用率达到95.4%超过阈值90%",
		"锂电池能量密度达到285Wh/kg，支持4C快充，10%-80%充电时间仅需14.5分钟",
		"A股代码301559、600519与港股00700.HK在2024财年分红率分别为35%、52%与18%",
		"标准大气压101.325kPa下，纯水沸点为100.0℃（373.15K），冰点为0.0℃",
		"本次压测并发数5000 QPS，吞吐量达到1.2GB/s，错误率低于0.001%",
		"零件公差要求为±0.005mm，表面粗糙度Ra≤0.8μm，硬度HRC58-62",
		"航班CA1831计划于08:15从PEK起飞，预计10:40抵达SHA，准点率92.4%",
		"建筑抗震设防烈度8度，设计基本地震加速度值0.20g，混凝土强度等级C40",
		"射频信号工作频段3.5GHz-4.9GHz，带宽100MHz，发射功率43dBm（20W）",
		"基金近一年年化收益率11.24%，最大回撤-4.87%，夏普比率1.86，管理费率0.50%/年",
		"音频采样率48kHz、位深24-bit、双声道码率320kbps，总时长03:45.120",
		"快递包裹尺寸45cm×30cm×20cm，毛重3.65kg，计费重量按4.0kg结算",
		"Python 3.11.9与Go 1.22.5在macOS 14.6.1 arm64平台上的基准测试对比",
		"第42届会议于2025年10月15日至10月18日在北京国家会议中心召开",
		"优惠券满300减50、满1000减180，叠加8.8折会员权益后实付788.40元",
		"电机额定功率7.5kW、额定电压380V、额定电流15.4A、防护等级IP65",
		"PM2.5日均浓度32μg/m³，AQI指数46，空气质量等级为优（一级）",
		"土壤pH值6.5-7.2，有机质含量≥2.5%，氮磷钾配比15-15-15",
		"数据库单表行数突破1.5亿行，索引体积42.8GB，冷数据归档周期180天",
	)

	// 4. Code, CLI, paths, URLs, emails, IPs — 20 samples
	add("code_paths_urls",
		"go test -v -race -tags=integration -count=1 ./tokenize ./weight ./query",
		"curl -sS -H 'Authorization: Bearer sk-123456' https://api.example.com/v1/chat/completions",
		"FATAL: password authentication failed for user \"postgres\" at 127.0.0.1:5432",
		"/opt/homebrew/Cellar/postgresql@18/18.4/bin/psql -h 192.168.1.100 -p 5432 -U admin",
		"SELECT id, ts_rank('{0.1,0.2,0.4,1.0}'::float4[], tsv, to_tsquery('simple', 'foo | bar')) FROM docs;",
		"Error: ENOENT: no such file or directory, open '/var/log/nginx/access_20261210.log'",
		"联系技术支持 support@example-corp.co.jp 或访问 https://docs.example.org/rag/guide#hybrid",
		"func (p *Planner) Build(text string, opts ...Option) Plan { return p.buildInternal(text) }",
		"git rebase -i HEAD~5 && git push --force-with-lease origin feat/query-ir-v2",
		"CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -ldflags='-s -w' -o bin/server ./cmd/server",
		"python3 -m pytest tests/core/rag/nlp/test_pg_query_integration.py -k 'test_proximity'",
		"kubectl logs -n prod-rag deploy/rag-gateway --tail=200 --since=15m | grep -i timeout",
		"0x7fff5fbff8c0 SIGSEGV: segmentation violation in internal/raganalyzer/cpp/rag_analyzer.cpp:412",
		"CREATE INDEX idx_chunks_tsv ON rag_chunks USING GIN (tsv) WITH (fastupdate = off);",
		"docker run --rm -p 8080:8080 -e DB_DSN='postgres://user:pass@db:5432/rag?sslmode=disable' app:latest",
		"export LDFLAGS='-L/usr/local/lib -lm' && clang++ -std=c++17 -O2 -Wall analyzer.cpp",
		"JSONPath $.data.items[0].metadata.source_url 匹配失败，返回 null",
		"Regex ^[A-Za-z_][A-Za-z0-9_]*$ 用于校验 FTS5 列名防止 SQL 注入",
		"IPv4 10.24.0.15/24 与 IPv6 2001:db8::1 之间的 NAT64 转换规则",
		"HTTP/1.1 429 Too Many Requests Retry-After: 60 X-Request-Id: req_9f8a7b6c",
	)

	// 5. Traditional Chinese + Full-width + Noisy punctuation/Emoji — 20 samples
	add("trad_fullwidth_noisy",
		"請問臺灣銀行企業網銀Ｕ盾驅動程式怎麼安裝？",
		"【重要通知】2026年Q1 OKR評審！！！😊詳見 https://example.com/okr",
		"網絡安全與數據隱私保護條例（２０２５年修訂版）",
		"人工智能與機器學習在金融風控系統中的應用實踐",
		"ＡＩ大模型檢索增強生成（ＲＡＧ）技術架構白皮書",
		"關於加強企業內部審計監督與合規管理的指導意見",
		"軟體開發流程中的持續整合（ＣＩ）與持續部署（ＣＤ）",
		"請問這個訂單為什麼已經付款了卻一直顯示待發貨啊？？？😭😭",
		"★限時特惠★全場滿５００減１００！！點擊領取優惠券👉立即購買",
		"雲端運算、大數據分析與物聯網技術在智慧醫療的落地案例",
		"繁體中文與簡體中文混合搜尋時的字詞正規化處理方案",
		"ＰｏｓｔｇｒｅＳＱＬ全文檢索與ＳＱＬｉｔｅ　ＦＴＳ５效能實測報告",
		"電子商務平台消費者權益保護與七日無理由退換貨細則",
		"醫療機構電子病歷系統資訊安全管理規範（試行）",
		"半導體製程微縮至２奈米節點面臨的物理極限與封裝創新",
		"！！！警告！！！磁碟空間不足９８％請立即清理日誌檔案⚠️⚠️",
		"國稅局個人綜合所得稅網路申報系統操作手冊Ｖ３．２",
		"員工帶薪年假申請流程與未休假工資折算標準說明書",
		"高速鐵路列車控制系統通訊協定與冗餘備援設計方案",
		"區塊鏈智能合約安全審計常見漏洞清單（重入攻擊、整數溢位）",
	)

	// 6. Named entities: people, orgs, stocks, medical/chemical terms — 20 samples
	add("named_entities",
		"欧阳修和苏轼在北宋文学史上的主要成就对比",
		"司马迁撰写史记与班固撰写汉书的史学体例差异",
		"中集环科301559和贵州茅台600519的毛利率走势分析",
		"宁德时代300750与比亚迪002594在磷酸铁锂电池领域的竞争格局",
		"阿司匹林肠溶片、氯吡格雷与替格瑞洛的抗血小板作用机制",
		"奥美拉唑、雷贝拉唑与艾司奥美拉唑治疗胃食管反流病疗效比较",
		"聚四氟乙烯涂层与碳化硅陶瓷材料在高温耐腐蚀阀门中的应用",
		"中国移动通信集团有限公司在算力网络与九天大模型方面的布局",
		"中国科学院计算技术研究所发布的开源处理器芯片生态进展",
		"诸葛亮出师表与岳飞满江红的历史背景及文学价值",
		"上海证券交易所科创板与深圳证券交易所创业板上市审核标准",
		"清华大学、北京大学与浙江大学在计算机学科评估中的排名变化",
		"二甲双胍联合达格列净治疗2型糖尿病合并慢性肾脏病临床研究",
		"阿莫西林克拉维酸钾与头孢呋辛酯在社区获得性肺炎中的用药选择",
		"长三角一体化示范区、粤港澳大湾区与京津冀协同发展规划纲要",
		"张仲景伤寒杂病论与李时珍本草纲目对中医药学的历史贡献",
		"招商银行、工商银行与建设银行的净息差及不良贷款率对比",
		"磷酸奥司他韦胶囊与玛巴洛沙韦片治疗甲型流感病毒的给药方案",
		"国家发展和改革委员会与工业和信息化部联合印发绿色制造指南",
		"王阳明心学知行合一思想对明清社会文化的影响",
	)

	// 7. Compound words & fine-grained splitting stress cases — 20 samples
	add("compound_finegrained",
		"中华人民共和国全国人民代表大会常务委员会",
		"国务院国有资产监督管理委员会内部审计工作指导意见",
		"自然语言处理与检索增强生成系统架构设计",
		"分布式关系型数据库高可用主从复制与故障切换",
		"新能源汽车动力电池热管理系统液冷板设计规范",
		"医疗保险异地就医直接结算备案流程指南",
		"上市公司信息披露管理办法与内部控制评价指引",
		"人工智能生成合成内容标识办法实施细则",
		"计算机软件著作权登记申请表填写说明",
		"城市轨道交通自动售检票系统技术规范",
		"食品安全国家标准预包装食品营养标签通则",
		"银行间债券市场非金融企业债务融资工具管理办法",
		"企业安全生产标准化基本规范评审细则",
		"数据出境安全评估申报指南与个人信息保护认证",
		"工业互联网标识解析二级节点建设运营规范",
		"高新技术企业认定管理工作指引研发费用归集",
		"知识产权质押融资风险补偿基金管理暂行办法",
		"跨境电子商务零售进口商品清单与税收政策",
		"建筑工程施工质量验收统一标准与消防设计审查",
		"民用无人驾驶航空器飞行管理暂行条例实名登记",
	)

	// 8. Pure English: long sentences, stemming/lemmatization, hyphens, apostrophes — 20 samples
	add("english_general",
		"How does reciprocal rank fusion improve hybrid vector and full-text search accuracy?",
		"O'Reilly hands-on machine learning with scikit-learn, Keras, and PyTorch.",
		"The geese were running faster than the foxes across better-configured PostgreSQL databases.",
		"Fast car engine performance tuning guide for turbocharged direct-injection powertrains.",
		"Implementing zero-downtime schema migrations in high-throughput distributed PostgreSQL clusters.",
		"Comparing BM25 lexical scoring with dense bi-encoder embeddings and cross-encoder rerankers.",
		"State-of-the-art retrieval-augmented generation pipelines reduce hallucination in enterprise QA.",
		"Multi-tenant SaaS architecture requires strict row-level security and per-tenant rate limiting.",
		"Understanding copy-on-write semantics, lock-free atomic pointers, and memory reclamation in Go.",
		"End-to-end observability combines structured logging, distributed tracing, and RED metrics.",
		"Why does SQLite FTS5 return negative BM25 scores and how should they be normalized?",
		"Fine-tuning LoRA adapters on domain-specific legal contracts without catastrophic forgetting.",
		"Troubleshooting TLS handshake timeouts, SNI mismatches, and expired intermediate certificates.",
		"Event-driven microservices with transactional outbox pattern and idempotent message consumers.",
		"Evaluating information retrieval systems using Recall@K, MRR, MAP, and NDCG@10 metrics.",
		"Self-hosted open-source search engines: Elasticsearch, OpenSearch, Meilisearch, and Tantivy.",
		"Optimizing cgo boundary crossings by batching C++ analyzer invocations and pooling workers.",
		"What's the difference between stemming and lemmatization in English NLP preprocessing?",
		"High-availability Kubernetes ingress controllers with blue-green and canary traffic splitting.",
		"Memory-mapped double-array tries enable sub-millisecond cold reloads of 550k-entry lexicons.",
	)

	// 9. Multilingual Latin & diacritics — 15 samples
	add("multilingual_latin",
		"résumés cafés naïve PostgreSQL configuration",
		"daňové priznanie pre živnostníkov na Slovensku",
		"tôi đang học tiếng Việt tại Hà Nội và Đà Nẵng",
		"Häuser Straße größer Überprüfung der Datenbankkonfiguration",
		"L'équipe française étudie les réseaux de neurones profonds",
		"Información técnica sobre búsqueda híbrida y recuperación de documentos",
		"Avaliação de desempenho de ações e índices financeiros em São Paulo",
		"Łódź Kraków Gdańsk wyszukiwanie pełnotekstowe w bazie danych",
		"Příliš žluťoučký kůň úpěl ďábelské ódy",
		"Különleges karakterek kezelése magyar nyelvű keresőrendszerekben",
		"Sökning med diakritiska tecken i Göteborg och Malmö",
		"Hyvää päivää, tämä on suomenkielinen hakutesti",
		"Îmbunătățirea căutării textuale în limba română",
		"Istanbul ve Ankara'daki veri merkezlerinde yüksek erişilebilirlik",
		"naïve façade jalapeño piñata fiancé résumé exposé",
	)

	// 10. Short-token merge boundaries — 10 samples
	add("short_token_merge",
		"多 工位 CNC 加工 中心 A 级 精度 标准",
		"单 片 机 STM32 F4 系列 GPIO 引 脚 配 置",
		"高 压 10 kV 配 电 室 安 全 操 作 规 程",
		"双 核 CPU L1 L2 缓 存 一 致 性 协 议",
		"三 维 CAD 模 型 STEP 格式 导 入 失 败",
		"低 功 耗 BLE 5.3 蓝 牙 模 组 休 眠 电 流",
		"全 自 动 SMT 贴 片 机 0402 电 阻 焊 接",
		"无 刷 DC 电 机 FOC 矢 量 控 制 算 法",
		"医 用 N95 口 罩 过 滤 效 率 检 测 报 告",
		"汽 车 L2 级 辅 助 驾 驶 ACC 自 适 应 巡 航",
	)

	return samples
}

func TestDeepTokenizationParityVsPythonRAGFlow(t *testing.T) {
	pyBin := os.Getenv("YUWEN_TEST_RAGFLOW_PY")
	if pyBin == "" {
		t.Skip("set YUWEN_TEST_RAGFLOW_PY to run 200-sample Go vs Python RAGFlow tokenization parity")
	}
	st := initScenarioStack(t)

	samples := deepTokenizationSamples()
	texts := make([]string, len(samples))
	for i, s := range samples {
		texts[i] = s.text
	}

	inputJSON, err := json.Marshal(texts)
	if err != nil {
		t.Fatalf("marshal samples: %v", err)
	}

	pyScript := `
import json, sys, os
sys.path.insert(0, os.environ["RAGFLOW_BACKEND_DIR"])
from app.core.rag.nlp import LexSynth
ls = LexSynth()
texts = json.load(sys.stdin)
out = []
for tx in texts:
    toks = ls.tokenizer.tokenize(tx).split()
    fg = ls.tokenizer.fine_grained_tokenize(" ".join(toks)).split()
    out.append({"tok": toks, "fg": fg})
json.dump(out, sys.stdout, ensure_ascii=False)
`
	backendDir := envOr("YUWEN_TEST_RAGFLOW_BACKEND_DIR", "/Users/liurui/githome/dacp/synapse-agent/backend")
	nltkData := envOr("NLTK_DATA", "/Users/liurui/nltk_data")

	cmd := exec.Command(pyBin, "-c", pyScript)
	cmd.Env = append(os.Environ(),
		"RAGFLOW_BACKEND_DIR="+backendDir,
		"NLTK_DATA="+nltkData,
	)
	cmd.Stdin = bytes.NewReader(inputJSON)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("python RAGFlow baseline failed: %v\nstderr:\n%s", err, stderr.String())
	}

	type pyOut struct {
		Tok []string `json:"tok"`
		FG  []string `json:"fg"`
	}
	var pyResults []pyOut
	if err := json.Unmarshal(stdout.Bytes(), &pyResults); err != nil {
		t.Fatalf("unmarshal python output: %v\nstdout prefix: %.300s", err, stdout.String())
	}
	if len(pyResults) != len(samples) {
		t.Fatalf("python returned %d results, want %d", len(pyResults), len(samples))
	}

	type catStats struct {
		count      int
		tokExact   int
		fgExact    int
		tokJaccs   []float64
		fgJaccs    []float64
		worstDiffs []string
	}
	byCat := make(map[string]*catStats)
	var catOrder []string
	var allTokJaccs, allFGJaccs []float64
	totalTokExact, totalFGExact := 0, 0

	for i, s := range samples {
		cs, ok := byCat[s.category]
		if !ok {
			cs = &catStats{}
			byCat[s.category] = cs
			catOrder = append(catOrder, s.category)
		}
		goTok := st.seg.SegmentStrings(s.text)
		goFG := st.seg.FineGrained(goTok)
		pyTok := pyResults[i].Tok
		pyFG := pyResults[i].FG

		tj := tokenJaccard(goTok, pyTok)
		fj := tokenJaccard(goFG, pyFG)
		cs.count++
		cs.tokJaccs = append(cs.tokJaccs, tj)
		cs.fgJaccs = append(cs.fgJaccs, fj)
		allTokJaccs = append(allTokJaccs, tj)
		allFGJaccs = append(allFGJaccs, fj)

		if strings.Join(goTok, " ") == strings.Join(pyTok, " ") {
			cs.tokExact++
			totalTokExact++
		} else if tj < 0.90 && len(cs.worstDiffs) < 3 {
			cs.worstDiffs = append(cs.worstDiffs, fmt.Sprintf("  jacc=%.2f text=%q\n    go=%v\n    py=%v", tj, truncateRunes(s.text, 48), truncateSlice(goTok, 16), truncateSlice(pyTok, 16)))
		}
		if strings.Join(goFG, " ") == strings.Join(pyFG, " ") {
			cs.fgExact++
			totalFGExact++
		}
	}

	t.Logf("=== Deep Tokenization Parity: Go yuwen vs Python RAGFlow (%d samples across %d categories) ===", len(samples), len(catOrder))
	t.Logf("%-22s | %3s | %10s | %7s | %7s | %7s | %10s | %7s",
		"Category", "N", "TokExact", "TokMean", "TokP10", "TokMin", "FGExact", "FGMean")
	for _, cat := range catOrder {
		cs := byCat[cat]
		t.Logf("%-22s | %3d | %4d/%-3d   |  %.4f |  %.4f |  %.4f | %4d/%-3d   |  %.4f",
			cat, cs.count,
			cs.tokExact, cs.count, meanFloat(cs.tokJaccs), percentileFloat(cs.tokJaccs, 0.10), minFloat(cs.tokJaccs),
			cs.fgExact, cs.count, meanFloat(cs.fgJaccs),
		)
	}
	t.Logf("%-22s | %3d | %4d/%-3d   |  %.4f |  %.4f |  %.4f | %4d/%-3d   |  %.4f",
		"OVERALL", len(samples),
		totalTokExact, len(samples), meanFloat(allTokJaccs), percentileFloat(allTokJaccs, 0.10), minFloat(allTokJaccs),
		totalFGExact, len(samples), meanFloat(allFGJaccs),
	)

	t.Logf("--- Sample Divergences (tokJaccard < 0.90, up to 3 per category) ---")
	for _, cat := range catOrder {
		cs := byCat[cat]
		if len(cs.worstDiffs) == 0 {
			continue
		}
		t.Logf("[%s]:\n%s", cat, strings.Join(cs.worstDiffs, "\n"))
	}

	// Guardrail: pure Chinese long paragraphs, named entities, and compound words
	// must maintain very high parity with Python RAGFlow.
	for _, strictCat := range []string{"long_zh_paragraph", "named_entities", "compound_finegrained", "short_token_merge"} {
		cs := byCat[strictCat]
		if mean := meanFloat(cs.tokJaccs); mean < 0.90 {
			t.Fatalf("category %s mean token Jaccard = %.4f (< 0.90)", strictCat, mean)
		}
	}
}

// ============================================================================
// Part 2: Large-Corpus (1,000+ docs) Hard-Negative & Top-K Truncation Benchmark
// ============================================================================

type deepEvalQuery struct {
	id         string
	domain     string
	text       string
	goldIDs    []string // relevant doc IDs (1-2 per query)
	primaryID  string   // ideal Top-1 doc ID
	hardNegIDs []string // tracked hard negatives for diagnostic visibility
}

type domainSeed struct {
	name          string
	coreEntity    string
	altEntities   []string
	coreTopic     string
	altTopics     []string
	commonNoise   []string // high-freq domain boilerplate words
	queries       []domainQuerySeed
	revProxPair   [2]string // for reversed-order proximity distractor
	longFiller    string    // realistic long boilerplate paragraph for length-norm stress
}

type domainQuerySeed struct {
	suffix      string
	queryText   string
	gold1Title  string
	gold1Kwd    string
	gold1Body   string
	gold2Title  string
	gold2Body   string // secondary relevant doc (no important_kwd boost!)
	nearMisses  []string
}

func buildDeepCorpusAndQueries() ([]corpusDoc, []deepEvalQuery) {
	seeds := []domainSeed{
		{
			name:        "pg_db",
			coreEntity:  "PostgreSQL",
			altEntities: []string{"MySQL", "Oracle", "ClickHouse", "SQLite", "CockroachDB"},
			coreTopic:   "向量数据库索引与全文检索",
			altTopics:   []string{"主从流复制", "连接池管理", "表分区归档", "逻辑备份恢复", "事务隔离级别"},
			commonNoise: []string{"数据库", "配置", "索引", "查询", "性能", "优化", "参数", "系统"},
			revProxPair: [2]string{"向量", "索引"},
			longFiller:  "在企业级关系型数据库运维实践中，数据库配置参数、数据库索引设计、数据库查询性能与数据库系统监控需要统筹规划。合理的数据库配置与索引策略能够显著降低查询响应延迟，避免全表扫描引发的系统性能瓶颈，同时需要结合业务读写比例持续评估查询执行计划与内存缓存命中率。",
			queries: []domainQuerySeed{
				{
					suffix:     "pgvector_hnsw",
					queryText:  "如何配置PostgreSQL pgvector HNSW向量索引ef_construction参数",
					gold1Title: "PostgreSQL pgvector HNSW 向量索引参数配置指南",
					gold1Kwd:   "PostgreSQL pgvector HNSW ef_construction",
					gold1Body:  "在 PostgreSQL 中使用 pgvector 创建 HNSW 向量索引时，合理调大 ef_construction 与 m 参数可显著提升高维向量近邻检索召回率，建索引阶段建议调高 maintenance_work_mem。",
					gold2Title: "pgvector 近似最近邻索引构建调优实战",
					gold2Body:  "针对百万级向量检索场景，PostgreSQL 的 pgvector 插件支持 HNSW 图索引；构建期将 ef_construction 设置为 128 至 200 能在构建耗时与查询精度之间取得平衡。",
					nearMisses: []string{
						"在 PostgreSQL 中使用 pgvector 创建 IVFFlat 向量索引时，需要合理设置 lists 聚类中心数量与 probes 探测桶数，构建前需先写入样本数据以保证聚类质量。",
						"MySQL 8.4 与 ClickHouse 向量索引配置参数说明，本文介绍磁盘索引与内存缓存参数调优，不包含 PostgreSQL HNSW 配置。",
						"PostgreSQL B-Tree 与 GIN 全文倒排索引参数调优指南，重点讲解 fastupdate 与 pending list 清理机制对写入性能的影响。",
					},
				},
				{
					suffix:     "pg_repack",
					queryText:  "PostgreSQL表膨胀VACUUM FULL锁表替代方案pg_repack在线重组",
					gold1Title: "PostgreSQL 表膨胀治理与 pg_repack 在线重组手册",
					gold1Kwd:   "PostgreSQL VACUUM FULL pg_repack 表膨胀",
					gold1Body:  "生产环境 PostgreSQL 出现严重表膨胀时，执行 VACUUM FULL 会持有排他锁阻塞业务读写；推荐采用 pg_repack 扩展通过影子表与触发器实现无锁在线表重组。",
					gold2Title: "避免排他锁阻塞的数据库空间回收方案",
					gold2Body:  "对于高频更新导致的死元组堆积与表膨胀，除了调优 autovacuum 阈值外，还可以使用 pg_repack 工具在不中断 PostgreSQL 在线事务的前提下回收磁盘空间。",
					nearMisses: []string{
						"PostgreSQL autovacuum 后台清理进程工作原理与 cost_limit 参数配置说明，适合日常预防死元组累积。",
						"PostgreSQL 执行 VACUUM ANALYZE 更新表统计信息以修正查询优化器行数估算偏差的操作指南。",
						"MySQL InnoDB 表碎片整理与 pt-online-schema-change 在线重建表操作步骤。",
					},
				},
				{
					suffix:     "pg_tsrank",
					queryText:  "PostgreSQL setweight与ts_rank全文检索权重数组配置方法",
					gold1Title: "PostgreSQL setweight 与 ts_rank 权重分级检索实践",
					gold1Kwd:   "PostgreSQL setweight ts_rank 全文检索",
					gold1Body:  "PostgreSQL 全文检索可通过 setweight 将标题、关键词与正文分别标注为 A/B/C/D 四个等级，查询时向 ts_rank 传入 {D,C,B,A} 浮点权重数组实现字段加权排序。",
					gold2Title: "利用 tsvector 权重桶提升倒排检索相关性",
					gold2Body:  "在构建复合 tsvector 时，将核心关键词设为 A 级、标题设为 C 级、正文设为 D 级，并配合 ts_rank 的归一化选项即可在 PostgreSQL 中实现多字段相关性打分。",
					nearMisses: []string{
						"PostgreSQL pg_trgm 三元组模糊匹配索引与 similarity 相似度阈值调优指南。",
						"SQLite FTS5 虚拟表 bm25() 列权重参数顺序与 MATCH 表达式语法说明。",
						"PostgreSQL simple 与 english 分词字典配置区别及自定义停用词表加载方法。",
					},
				},
				{
					suffix:     "pg_partition",
					queryText:  "PostgreSQL大表按月声明式分区裁剪与历史分区detach归档",
					gold1Title: "PostgreSQL 声明式时间分区与历史数据归档规范",
					gold1Kwd:   "PostgreSQL 声明式分区 分区裁剪 detach",
					gold1Body:  "面对亿级日志流水表，PostgreSQL 声明式按月范围分区支持查询期自动分区裁剪；历史冷数据可通过 ALTER TABLE DETACH PARTITION CONCURRENTLY 低锁卸载并归档。",
					gold2Title: "超大规模时序表在线切分与冷热分离方案",
					gold2Body:  "采用按月声明式分区后，PostgreSQL 优化器会根据时间条件跳过无关子表，结合 detach 卸载旧分区避免了大批量 DELETE 引起的表膨胀。",
					nearMisses: []string{
						"PostgreSQL 哈希分区在多租户均匀打散写入热点场景中的设计与限制。",
						"ClickHouse 按月 TTL 自动过期清理与冷热分层存储策略配置指南。",
						"PostgreSQL 逻辑复制发布订阅模式下分区表同步配置注意事项。",
					},
				},
				{
					suffix:     "pg_wal_archive",
					queryText:  "PostgreSQL基于WAL归档的PITR时间点恢复配置步骤",
					gold1Title: "PostgreSQL WAL 归档与 PITR 时间点恢复演练手册",
					gold1Kwd:   "PostgreSQL WAL归档 PITR 时间点恢复",
					gold1Body:  "开启 archive_mode 与 archive_command 持续归档 WAL 日志后，配合 pg_basebackup 基础备份和 recovery_target_time 参数，即可将 PostgreSQL 精确恢复至误删前任意时间点。",
					gold2Title: "误删表后的数据库精确回滚应急预案",
					gold2Body:  "当生产库发生误操作时，运维人员应拉取最近一次基础备份并重放连续 WAL 归档段，通过 PITR 时间点恢复将业务数据回溯到故障发生前一秒。",
					nearMisses: []string{
						"PostgreSQL 流复制主备延迟排查与 replication slot 堆积导致磁盘打满处理。",
						"PostgreSQL pg_dump 与 pg_restore 逻辑备份多线程并发导入导出参数说明。",
						"MySQL binlog 基于 GTID 的误删数据闪回恢复工具使用教程。",
					},
				},
			},
		},
		{
			name:        "cn_law",
			coreEntity:  "中华人民共和国刑法",
			altEntities: []string{"中华人民共和国民法典", "中华人民共和国劳动法", "中华人民共和国公司法", "行政处罚法"},
			coreTopic:   "刑期折抵与法律责任认定",
			altTopics:   []string{"合同违约赔偿", "劳动争议仲裁", "股权转让效力", "行政复议期限"},
			commonNoise: []string{"法律", "规定", "条文", "责任", "适用", "司法", "条款", "裁定"},
			revProxPair: [2]string{"拘役", "期限"},
			longFiller:  "根据国家现行法律法规与司法解释的总体规定，各类民事、刑事与行政法律条文均明确了当事人的法定权利义务及相应法律责任。司法机关在适用法律条款作出裁定与判决时，应当严格遵循以事实为根据、以法律为准绳的基本原则，全面审查证据链条并依法保障当事人诉讼权利。",
			queries: []domainQuerySeed{
				{
					suffix:     "law_art44",
					queryText:  "中华人民共和国刑法第四十四条关于拘役期限和先行羁押折抵的规定",
					gold1Title: "中华人民共和国刑法 第四十四条（拘役刑期计算）",
					gold1Kwd:   "刑法 第四十四条 拘役期限 羁押折抵",
					gold1Body:  "中华人民共和国刑法第四十四条规定，拘役的刑期，从判决执行之日起计算；判决执行以前先行羁押的，羁押一日折抵刑期一日。",
					gold2Title: "拘役刑期起算日与审前羁押折抵规则解读",
					gold2Body:  "依照我国刑法第四十四条，判处拘役的刑期自判决正式交付执行之日起算，审前先行羁押天数按一日折抵一日扣减剩余拘役期限。",
					nearMisses: []string{
						"中华人民共和国刑法第四十二条规定，拘役的期限，为一个月以上六个月以下。",
						"中华人民共和国刑法第四十一条规定，管制的刑期，从判决执行之日起计算；判决执行以前先行羁押的，羁押一日折抵刑期二日。",
						"中华人民共和国刑法第四十七条规定，有期徒刑的刑期，从判决执行之日起计算；判决执行以前先行羁押的，羁押一日折抵刑期一日。",
					},
				},
				{
					suffix:     "law_art1198",
					queryText:  "民法典第一千一百九十八条公共场所经营者安全保障义务侵权责任",
					gold1Title: "民法典第一千一百九十八条 安全保障义务解读",
					gold1Kwd:   "民法典 第一千一百九十八条 安全保障义务 侵权责任",
					gold1Body:  "中华人民共和国民法典第一千一百九十八条规定，宾馆、商场、银行、车站等公共场所经营者未尽到安全保障义务造成他人损害的，应当承担侵权责任；因第三人行为造成损害的，承担相应补充责任。",
					gold2Title: "商场与酒店未尽安全保障义务的补充赔偿责任分析",
					gold2Body:  "在公共场所人身损害纠纷中，法院依据民法典第一千一百九十八条审查经营者是否履行了合理警示与救助义务，并在第三人侵权情形下判定经营者的补充责任范围。",
					nearMisses: []string{
						"中华人民共和国民法典第一千一百九十七条规定，网络服务提供者知道或者应当知道网络用户利用其网络服务侵害他人民事权益，未采取必要措施的，承担连带责任。",
						"中华人民共和国民法典第一千二百零二条规定，因产品存在缺陷造成他人损害的，生产者应当承担侵权责任。",
						"中华人民共和国消费者权益保护法关于经营者提供商品服务真实信息义务的规定。",
					},
				},
				{
					suffix:     "law_labor_47",
					queryText:  "劳动合同法第四十七条经济补偿N+1计算标准与十二年封顶规定",
					gold1Title: "劳动合同法第四十七条 经济补偿计算标准详解",
					gold1Kwd:   "劳动合同法 第四十七条 经济补偿 十二年封顶",
					gold1Body:  "劳动合同法第四十七条明确，经济补偿按劳动者在本单位工作的年限，每满一年支付一个月工资标准；月工资高于当地社平工资三倍的，按三倍支付且支付年限最高不超过十二年。",
					gold2Title: "高薪员工离职经济补偿三倍社平封顶实务指引",
					gold2Body:  "实务中计算解除劳动合同经济补偿金时，需依据第四十七条核定工作年限折算规则，并对超过上年度职工月平均工资三倍的工资基数适用十二年年限上限。",
					nearMisses: []string{
						"劳动合同法第三十九条规定，劳动者严重违反用人单位规章制度的，用人单位可以解除劳动合同且无需支付经济补偿。",
						"劳动合同法第八十七条规定，用人单位违法解除或者终止劳动合同的，应当依照经济补偿标准的二倍向劳动者支付赔偿金。",
						"劳动争议调解仲裁法关于仲裁时效为一年自当事人知道或者应当知道权利被侵害之日起计算的规定。",
					},
				},
				{
					suffix:     "law_data_export",
					queryText:  "数据出境安全评估办法规定重要数据与百万个人信息出境申报条件",
					gold1Title: "数据出境安全评估办法 申报条件与流程指引",
					gold1Kwd:   "数据出境 安全评估 重要数据 个人信息",
					gold1Body:  "根据数据出境安全评估办法，数据处理者向境外提供重要数据，或者关键信息基础设施运营者及处理一百万人以上个人信息的数据处理者向境外提供个人信息，应当向国家网信部门申报安全评估。",
					gold2Title: "企业跨境数据传输合规门槛与标准合同衔接指南",
					gold2Body:  "跨国企业在触发重要数据或超百万级个人信息出境门槛时，必须前置履行数据出境安全评估申报程序，未达门槛者可依法选择个人信息出境标准合同备案。",
					nearMisses: []string{
						"中华人民共和国网络安全法关于关键信息基础设施运营者采购网络产品应当进行国家安全审查的规定。",
						"个人信息保护法关于敏感个人信息处理应当取得个人单独同意并告知必要性与影响的规定。",
						"电子商务法关于平台经营者保存商品和服务交易信息不少于三年的合规要求。",
					},
				},
				{
					suffix:     "law_patent_equiv",
					queryText:  "发明专利侵权纠纷中权利要求等同原则与现有技术抗辩认定标准",
					gold1Title: "发明专利侵权判定：等同原则与现有技术抗辩",
					gold1Kwd:   "发明专利 等同原则 现有技术抗辩 权利要求",
					gold1Body:  "最高人民法院司法解释明确，专利侵权比对除字面侵权外还适用等同原则，即以基本相同的手段实现基本相同的功能达到基本相同的效果；若被诉技术方案落入现有技术范畴，则现有技术抗辩成立。",
					gold2Title: "知识产权法院专利技术特征比对实务要点",
					gold2Body:  "在发明专利民事诉讼中，被告主张现有技术抗辩时，法院将被诉侵权技术方案与申请日前公开的单一现有技术进行比对，同时结合捐献原则限制等同原则的过度扩张。",
					nearMisses: []string{
						"商标法关于驰名商标跨类保护与恶意抢注商标无效宣告的审查标准。",
						"著作权法关于计算机软件职务作品归属与合理使用边界的司法认定。",
						"反不正当竞争法关于商业秘密保密措施与反向工程合法性的界定。",
					},
				},
			},
		},
		{
			name:        "finance_report",
			coreEntity:  "中集环科301559",
			altEntities: []string{"宁德时代300750", "贵州茅台600519", "招商银行600036", "比亚迪002594"},
			coreTopic:   "年度财务报告与净利润分析",
			altTopics:   []string{"季度业绩预告", "研发费用投入", "分红派息方案", "资产负债率"},
			commonNoise: []string{"公司", "报告期", "同比", "增长", "营收", "利润", "财务", "股东"},
			revProxPair: [2]string{"净利润", "同比"},
			longFiller:  "报告期内，公司董事会与管理层持续优化财务结构与资本开支节奏，各项财务指标稳健运行。面对宏观市场波动，公司通过精细化成本管控提升毛利率水平，保持充沛的经营现金流以回报广大股东，后续将继续严格履行上市公司信息披露义务。",
			queries: []domainQuerySeed{
				{
					suffix:     "fin_301559",
					queryText:  "中集环科301559年报归母净利润同比增长比例与罐式集装箱营收",
					gold1Title: "中集环科(301559)年度财务报告核心数据摘要",
					gold1Kwd:   "中集环科 301559 年报 净利润",
					gold1Body:  "中集环科 301559 发布年度财务报告显示，报告期内公司罐式集装箱主营业务稳健，实现归属于上市公司股东的净利润同比增长 12.4%，海外市场订单保持领先。",
					gold2Title: "罐箱龙头企业年度经营业绩与盈利能力点评",
					gold2Body:  "作为全球罐式集装箱细分龙头，301559 中集环科在年报中披露归母净利润同比提升 12.4%，医疗装备部件等新兴业务占比稳步提高。",
					nearMisses: []string{
						"中集环科 301559 2024年第三季度业绩预告：预计前三季度营业收入与毛利率环比保持平稳，未涉及全年净利润终值。",
						"宁德时代 300750 年度财务报告摘要：动力电池出货量全球第一，归母净利润同比增长 15.2%。",
						"中集集团年度报告分析：标准干货集装箱需求回暖带动营收大幅增长，与中集环科单独披露数据口径不同。",
					},
				},
				{
					suffix:     "fin_q1_2025",
					queryText:  "2025年第一季度营业收入12.5亿元同比增长18.6%业绩公告",
					gold1Title: "2025年第一季度经营业绩自愿性披露公告",
					gold1Kwd:   "2025 第一季度 12.5亿元 18.6%",
					gold1Body:  "公司 2025 年第一季度实现营业收入 12.5 亿元人民币，相比上年同期同比增长 18.6%，主要得益于海外高端装备交付节奏加快与汇兑收益增加。",
					gold2Title: "一季度财报快评：营收增速超预期达18.6%",
					gold2Body:  "最新公告显示 2025 年 Q1 单季营收录得 12.5 亿元，同比增幅 18.6%，创近三年同期新高，毛利率同比改善 1.4 个百分点。",
					nearMisses: []string{
						"2024年第一季度经营业绩公告：公司实现营业收入 10.5 亿元，同比增长 9.2%。",
						"2025年半年度业绩预告：预计上半年累计营业收入突破 26 亿元，同比增长 16.0%。",
						"2025年第一季度研发费用专项说明：季度研发投入 1.8 亿元，占营收比重 14.4%。",
					},
				},
				{
					suffix:     "fin_catl_lfp",
					queryText:  "宁德时代300750神行超充磷酸铁锂电池4C快充能量密度财报披露",
					gold1Title: "宁德时代(300750)神行超充电池技术与量产进展",
					gold1Kwd:   "宁德时代 300750 神行超充 磷酸铁锂 4C",
					gold1Body:  "宁德时代 300750 年报重点披露神行超充磷酸铁锂电池已实现规模化装车，支持 4C 超快充，常温下充电 10 分钟可补能 400 公里，系统能量密度持续突破。",
					gold2Title: "磷酸铁锂快充路线放量带动电池龙头毛利率修复",
					gold2Body:  "根据 300750 投资者调研纪要，神行超充电池在磷酸铁锂体系上实现了 4C 快充与低温性能兼顾，成为公司动力电池板块的核心增量产品。",
					nearMisses: []string{
						"宁德时代 300750 麒麟三元锂电池 CTP 3.0 结构创新与体积利用率 72% 技术解析。",
						"比亚迪 002594 刀片磷酸铁锂电池针刺安全测试与整车一体化 CTB 架构介绍。",
						"碳酸锂现货价格波动对动力电池产业链上下游毛利率的敏感性测算。",
					},
				},
				{
					suffix:     "fin_bank_nim",
					queryText:  "招商银行600036净息差NIM走势与零售财富管理手续费收入分析",
					gold1Title: "招商银行(600036)年报深度拆解：净息差与财富管理",
					gold1Kwd:   "招商银行 600036 净息差 财富管理",
					gold1Body:  "招商银行 600036 报告期内净息差 NIM 维持在同业较高水平，低成本活期存款占比优势稳固；受费率下调影响，零售财富管理代销手续费及佣金净收入承压但 AUM 稳步增长。",
					gold2Title: "股份制银行息差承压背景下的零售业务韧性评估",
					gold2Body:  "对比主要上市银行财报，招商银行凭借高活期存款沉淀缓解了 LPR 重定价对净息差的冲击，私人银行与财富管理客户规模持续扩张。",
					nearMisses: []string{
						"工商银行与建设银行年度报告对比：国有大行不良贷款率与拨备覆盖率分析。",
						"招商银行信用卡交易额与消费贷款风险资产权重调整影响测算。",
						"央行降准降息周期下商业银行债券投资浮盈与非息收入结构变化。",
					},
				},
				{
					suffix:     "fin_sharpe",
					queryText:  "量化私募基金夏普比率1.86最大回撤-4.87%业绩归因报告",
					gold1Title: "多策略量化基金年度业绩归因与风控报告",
					gold1Kwd:   "量化基金 夏普比率 1.86 最大回撤",
					gold1Body:  "本量化中性产品近一年年化收益率 11.24%，最大回撤控制在 -4.87%，夏普比率达到 1.86，收益主要来源于量价高频因子超额与股指期货基差收敛。",
					gold2Title: "低回撤量化中性策略风险收益特征复盘",
					gold2Body:  "实盘跟踪数据显示，该基金在极端风格切换期间通过严控市值暴露将最大回撤压低至 -4.87%，录得 1.86 的优异夏普比率。",
					nearMisses: []string{
						"公募主动权益基金近三年年化收益率 8.5%，最大回撤 -22.3%，夏普比率 0.65。",
						"量化指增策略在微盘股流动性危机中的超额回撤复盘与风控改进方案。",
						"固定收益纯债基金久期配置、杠杆率与信用债违约风险防范指南。",
					},
				},
			},
		},
		{
			name:        "medical_clinical",
			coreEntity:  "二甲双胍",
			altEntities: []string{"格列美脲", "阿卡波糖", "达格列净", "司美格鲁肽", "胰岛素"},
			coreTopic:   "2型糖尿病用药不良反应与禁忌",
			altTopics:   []string{"高血压联合降压", "冠心病介入术后", "社区获得性肺炎", "胃食管反流病"},
			commonNoise: []string{"患者", "临床", "治疗", "药物", "剂量", "用药", "指南", "监测"},
			revProxPair: [2]string{"不良", "反应"},
			longFiller:  "在临床慢病规范化诊疗过程中，医师应当结合患者年龄、肝肾功能指标与合并症情况制定个体化药物治疗方案。用药期间需严格遵循临床诊疗指南要求定期随访监测，及时识别潜在药物不良反应并开展患者用药依从性教育。",
			queries: []domainQuerySeed{
				{
					suffix:     "med_metformin",
					queryText:  "2型糖尿病患者服用二甲双胍胃肠道不良反应与乳酸酸中毒禁忌",
					gold1Title: "盐酸二甲双胍片临床用药指南与不良反应警示",
					gold1Kwd:   "二甲双胍 2型糖尿病 不良反应 乳酸酸中毒",
					gold1Body:  "2型糖尿病患者初服盐酸二甲双胍片常见恶心、腹泻等胃肠道不良反应，建议随餐服用或换用缓释剂型；严重肾功能不全 eGFR<30 禁用以防乳酸酸中毒。",
					gold2Title: "口服降糖基石药物的肾功能监测与安全边界",
					gold2Body:  "临床使用二甲双胍治疗2型糖尿病时，需警惕造影剂检查前暂停用药及低氧血症状态下诱发乳酸酸中毒的风险，轻度胃肠道不适多在两周内耐受。",
					nearMisses: []string{
						"2型糖尿病患者服用格列美脲等磺脲类促泌剂时需重点防范夜间低血糖与体重增加不良反应。",
						"阿卡波糖通过抑制肠道α-葡萄糖苷酶降低餐后血糖，常见不良反应为腹胀与排气增多，无乳酸酸中毒风险。",
						"达格列净等 SGLT2 抑制剂具有心肾保护获益，用药期间需关注泌尿生殖道感染与酮症酸中毒警示。",
					},
				},
				{
					suffix:     "med_ami_pci",
					queryText:  "急性心肌梗死肌钙蛋白升高经皮冠状动脉介入PCI术后双联抗血小板治疗",
					gold1Title: "急性心肌梗死 PCI 介入术后双联抗血小板管理指南",
					gold1Kwd:   "急性心肌梗死 肌钙蛋白 PCI 双联抗血小板",
					gold1Body:  "急性心肌梗死患者确诊依赖心电图 ST 段演变及高敏心肌肌钙蛋白升高；急诊经皮冠状动脉介入治疗（PCI）植入支架后，常规需接受阿司匹林联合替格瑞洛或氯吡格雷的双联抗血小板治疗至少十二个月。",
					gold2Title: "冠脉支架术后抗栓疗程与出血风险权衡要点",
					gold2Body:  "对于肌钙蛋白显著升高的心梗患者，尽早开通闭塞血管实施 PCI 并规范维持双联抗血小板方案，可大幅降低支架内血栓形成与再发心梗风险。",
					nearMisses: []string{
						"稳定性心绞痛患者负荷心电图评估与硝酸酯类药物缓解发作的常规用药指导。",
						"心房颤动患者 CHA2DS2-VASc 评分与新型口服抗凝药利伐沙班出血风险监测。",
						"心力衰竭患者脑钠肽 BNP 指标解读与沙库巴曲缬沙坦滴定给药流程。",
					},
				},
				{
					suffix:     "med_flu_baloxavir",
					queryText:  "甲型流感奥司他韦与玛巴洛沙韦单次给药疗程对比",
					gold1Title: "甲型流感抗病毒药物：奥司他韦与玛巴洛沙韦对比",
					gold1Kwd:   "甲型流感 奥司他韦 玛巴洛沙韦 单次给药",
					gold1Body:  "治疗甲型流感时，磷酸奥司他韦需每日两次连续口服五天；而玛巴洛沙韦作为帽依赖性核酸内切酶抑制剂，全程仅需单次口服给药一次，症状出现 48 小时内使用效果最佳。",
					gold2Title: "流感季抗病毒口服药作用机制与临床选药建议",
					gold2Body:  "与连服五日的奥司他韦相比，玛巴洛沙韦凭借超长半衰期实现单剂完成疗程，显著提升依从性，但需注意避免与含钙铁镁制剂同服影响吸收。",
					nearMisses: []string{
						"社区获得性肺炎患者阿莫西林克拉维酸钾与左氧氟沙星经验性抗菌治疗方案。",
						"儿童支原体肺炎大环内酯类耐药形势下多西环素替代用药注意事项。",
						"季节性流感三价与四价灭活疫苗接种时间窗口及高危人群推荐。",
					},
				},
				{
					suffix:     "med_gerd_ppi",
					queryText:  "胃食管反流病奥美拉唑雷贝拉唑质子泵抑制剂餐前服药时间",
					gold1Title: "胃食管反流病质子泵抑制剂（PPI）规范服药指导",
					gold1Kwd:   "胃食管反流病 奥美拉唑 雷贝拉唑 餐前",
					gold1Body:  "奥美拉唑、雷贝拉唑等质子泵抑制剂（PPI）治疗胃食管反流病时，应在早餐前 30 至 60 分钟空腹整片吞服，以在壁细胞质子泵激活高峰期发挥最大抑酸效能。",
					gold2Title: "拉唑类抑酸药代谢差异与联合氯吡格雷注意事项",
					gold2Body:  "雷贝拉唑受 CYP2C19 基因多态性影响小于奥美拉唑，对于合并服用氯吡格雷的胃食管反流病患者，优先选用雷贝拉唑或泮托拉唑并在餐前半小时服用。",
					nearMisses: []string{
						"幽门螺杆菌四联根除方案中铋剂、克拉霉素与阿莫西林的十四天疗程说明。",
						"消化性溃疡并发上消化道出血时的内镜下止血指征与静脉抑酸策略。",
						"功能性消化不良患者促胃肠动力药莫沙必利的临床应用评价。",
					},
				},
				{
					suffix:     "med_htn_bp",
					queryText:  "高血压患者家庭自测血压135/85mmHg诊断阈值与晨峰血压监测",
					gold1Title: "中国高血压防治指南：家庭自测血压与晨峰监测",
					gold1Kwd:   "高血压 135/85mmHg 家庭自测 晨峰血压",
					gold1Body:  "家庭自测血压诊断高血压的阈值为 ≥135/85mmHg（低于诊室 140/90mmHg）；建议每日早晚各测两次，重点关注清晨起床后服药前的晨峰血压波动以预防心脑血管事件。",
					gold2Title: "诊室血压与家庭血压差异及白大衣高血压鉴别",
					gold2Body:  "连续七天家庭血压平均值达到 135/85mmHg 以上即可提示高血压，规范记录晨峰血压有助于医师调整长效降压药的给药时间。",
					nearMisses: []string{
						"原发性高血压患者限盐每日低于五克、规律有氧运动与减重等生活方式干预。",
						"妊娠期高血压疾病子痫前期预警指标与拉贝洛尔安全降压方案。",
						"24小时动态血压监测夜间勺型与非勺型血压节律的临床预后意义。",
					},
				},
			},
		},
		{
			name:        "k8s_ops",
			coreEntity:  "Kubernetes",
			altEntities: []string{"Docker", "Helm", "Istio", "Prometheus", "ArgoCD"},
			coreTopic:   "容器编排异常排查与集群调优",
			altTopics:   []string{"服务网格流量治理", "镜像仓库安全扫描", "CI/CD流水线构建", "节点内核调优"},
			commonNoise: []string{"集群", "容器", "节点", "服务", "排查", "配置", "日志", "监控"},
			revProxPair: [2]string{"内存", "上限"},
			longFiller:  "在云原生集群生产运维体系中，容器调度稳定性、节点资源利用率与微服务监控告警直接决定线上业务可用性。运维团队需要建立标准化的日志采集、指标监控与异常排查手册，确保各类集群配置变更可灰度、可回滚、可观测。",
			queries: []domainQuerySeed{
				{
					suffix:     "k8s_oom137",
					queryText:  "Kubernetes Pod CrashLoopBackOff OOMKilled Exit Code 137内存上限排查",
					gold1Title: "Kubernetes Pod CrashLoopBackOff 与 OOMKilled (137) 排查手册",
					gold1Kwd:   "Kubernetes CrashLoopBackOff OOMKilled 137",
					gold1Body:  "当 Kubernetes Pod 反复重启报 CrashLoopBackOff 且上一次终止原因为 OOMKilled (Exit Code 137) 时，说明容器触发 cgroup 内存上限被内核杀掉，需排查 JVM/Go 堆内存配置并调整 limits.memory。",
					gold2Title: "容器因 cgroup 内存超限触发 Exit Code 137 的定位步骤",
					gold2Body:  "通过 kubectl describe pod 查看 Last State 若显示 OOMKilled 退出码 137，应结合工作负载内存监控曲线区分突发流量峰值与内存泄漏问题。",
					nearMisses: []string{
						"Kubernetes Pod 长时间处于 ImagePullBackOff 状态排查：私有镜像仓库 Secret 凭证过期与网络代理配置。",
						"Kubernetes Pod 处于 Pending 状态无法调度：节点 CPU/GPU 资源不足或污点 Taint 容忍度未匹配。",
						"Kubernetes Pod 触发 Evicted 驱逐状态：节点临时存储 Ephemeral Storage 磁盘压力达到驱逐阈值。",
					},
				},
				{
					suffix:     "k8s_coredns",
					queryText:  "Kubernetes CoreDNS ndots:5导致DNS解析延迟放大与conntrack表满",
					gold1Title: "Kubernetes CoreDNS ndots:5 解析放大与 conntrack 调优",
					gold1Kwd:   "Kubernetes CoreDNS ndots conntrack",
					gold1Body:  "Kubernetes 默认 Pod resolv.conf 中 ndots:5 会导致外部域名被拼接多个 search 域重复查询，显著放大 CoreDNS 负载并耗尽节点 conntrack 表，建议部署 NodeLocal DNSCache 或调小 ndots。",
					gold2Title: "微服务外部域名解析偶发 5 秒超时根因分析",
					gold2Body:  "高并发短连接场景下，ndots:5 引发的无效 AAAA/A 记录查询容易触发 Linux conntrack UDP 竞争丢包，通过开启 NodeLocal DNSCache 与 TCP 上游转发可彻底消除 5 秒超时。",
					nearMisses: []string{
						"Kubernetes Ingress Nginx 控制器 upstream keepalive 连接复用与 502 超时参数配置。",
						"Kubernetes Service kube-proxy 从 iptables 模式切换至 IPVS 模式的性能基准对比。",
						"Linux 内核参数 net.core.somaxconn 与 tcp_tw_reuse 在高并发网关上的调优指南。",
					},
				},
				{
					suffix:     "k8s_hpa_custom",
					queryText:  "Kubernetes HPA基于Prometheus自定义QPS指标弹性扩缩容与冷却窗口",
					gold1Title: "Kubernetes HPA 接入 Prometheus 自定义指标扩缩容实战",
					gold1Kwd:   "Kubernetes HPA Prometheus 自定义指标 冷却窗口",
					gold1Body:  "通过 prometheus-adapter 暴露 Custom Metrics API 后，HPA v2 可依据业务 QPS 或队列积压量触发自动扩容，并利用 behavior.scaleDown.stabilizationWindowSeconds 冷却窗口防止指标抖动引起频繁缩容。",
					gold2Title: "避免弹性伸缩震荡的 HPA 稳定窗口策略配置",
					gold2Body:  "仅依赖 CPU 利用率往往滞后于流量洪峰，结合 Prometheus 自定义请求速率指标并配置合理的缩容冷却窗口，能让 Kubernetes 工作负载平稳应对突发流量。",
					nearMisses: []string{
						"Kubernetes VPA 垂直扩缩容自动推荐 Pod requests 内存与 CPU 规格的配置方法。",
						"Kubernetes Cluster Autoscaler 在云厂商节点池中触发自动弹出新节点的调度条件。",
						"Prometheus Server 远程写入 Thanos 对象存储实现跨集群长期指标保留架构。",
					},
				},
				{
					suffix:     "k8s_pdb_drain",
					queryText:  "Kubernetes节点维护drain时PodDisruptionBudget PDB保护最小可用副本",
					gold1Title: "Kubernetes 节点维护与 PodDisruptionBudget (PDB) 高可用保障",
					gold1Kwd:   "Kubernetes drain PodDisruptionBudget PDB",
					gold1Body:  "在对 Kubernetes 节点执行 kubectl drain 驱逐升级前，为核心有状态与无状态服务配置 PodDisruptionBudget（minAvailable 或 maxUnavailable），可确保自愿中断期间始终保留最小可用副本数。",
					gold2Title: "滚动升级与节点驱逐期间的零中断发布实践",
					gold2Body:  "正确设置 PDB 与 preStop 优雅停机钩子后，集群节点维护 drain 会按批次安全迁移 Pod，避免多个副本同时下线造成业务短暂不可用。",
					nearMisses: []string{
						"Kubernetes Pod 存活探针 livenessProbe 与就绪探针 readinessProbe 超时参数区别。",
						"Kubernetes StatefulSet 有状态应用持久化卷 PVC 挂载与有序扩缩容机制。",
						"Kubernetes RBAC 最小权限原则与 ServiceAccount Token 自动挂载关闭指南。",
					},
				},
				{
					suffix:     "k8s_istio_mtls",
					queryText:  "Istio服务网格STRICT模式双向mTLS加密与PeerAuthentication策略配置",
					gold1Title: "Istio 服务网格 PeerAuthentication 双向 mTLS 加密配置",
					gold1Kwd:   "Istio mTLS PeerAuthentication STRICT",
					gold1Body:  "在 Istio 服务网格中通过 PeerAuthentication 资源将命名空间或全网格模式设为 STRICT，可强制所有东西向 Sidecar 代理通信启用双向 mTLS 证书校验与链路加密。",
					gold2Title: "零信任微服务东西向流量加密迁移指南",
					gold2Body:  "建议先在 PERMISSIVE 宽容模式下完成所有工作负载 Sidecar 注入，确认无明文调用后再将 Istio PeerAuthentication 切换至 STRICT 双向 mTLS 模式。",
					nearMisses: []string{
						"Istio VirtualService 与 DestinationRule 实现按请求头权重比例灰度发布配置。",
						"Nginx 边缘网关配置 TLS 1.3 证书与 OCSP Stapling 加速 HTTPS 握手教程。",
						"Envoy Sidecar 代理内存占用优化：使用 Sidecar CRD 裁剪网格内可见服务范围。",
					},
				},
			},
		},
		{
			name:        "ai_rag",
			coreEntity:  "RAG检索增强生成",
			altEntities: []string{"Agent智能体", "微调LoRA", "知识图谱KG", "提示词工程"},
			coreTopic:   "混合检索重排与文档分块",
			altTopics:   []string{"模型量化推理", "上下文窗口管理", "多模态文档解析", "幻觉评测基准"},
			commonNoise: []string{"模型", "检索", "向量", "召回", "排序", "文本", "语义", "系统"},
			revProxPair: [2]string{"机器", "学习"},
			longFiller:  "在现代大模型检索增强生成系统中，文档预处理、文本分块、向量嵌入、全文检索召回与多路重排共同决定了最终问答质量。合理的检索架构需要在召回率、精确率与推理延迟之间做好平衡，并通过持续的离线评测集迭代优化模型与检索策略。",
			queries: []domainQuerySeed{
				{
					suffix:     "rag_rrf",
					queryText:  "How does reciprocal rank fusion RRF merge vector search and BM25 full-text results?",
					gold1Title: "Hybrid Search Architectures with Reciprocal Rank Fusion (RRF)",
					gold1Kwd:   "reciprocal rank fusion RRF hybrid search BM25",
					gold1Body:  "Reciprocal rank fusion (RRF) merges candidate lists from dense vector retrieval and BM25 full-text search using rank-based scores 1/(k+rank) without requiring cross-engine score calibration.",
					gold2Title: "Combining Lexical and Semantic Retrieval Without Score Normalization",
					gold2Body:  "Because cosine similarity and BM25 operate on incompatible scales, reciprocal rank fusion offers a robust parameter-light way to fuse dense and sparse rankings in RAG pipelines.",
					nearMisses: []string{
						"Linear score interpolation blends min-max normalized cosine similarity and BM25 scores with a tunable alpha weight.",
						"Cross-encoder rerankers score query-document pairs jointly using transformer self-attention for top-20 precision refinement.",
						"Dense bi-encoder retrieval maps queries and passages into a shared embedding space indexed with HNSW.",
					},
				},
				{
					suffix:     "rag_mmr",
					queryText:  "最大边际相关性MMR算法如何在RAG召回重排中平衡相关性与结果多样性",
					gold1Title: "MMR 最大边际相关性算法在 RAG 多样性去重中的应用",
					gold1Kwd:   "MMR 最大边际相关性 多样性 重排",
					gold1Body:  "最大边际相关性（MMR）在迭代选取 Top-K 文档块时，通过 lambda 参数同时权衡候选块与查询的相关性以及与已选集合的最大余弦相似度，有效减少冗余重复片段占满上下文窗口。",
					gold2Title: "消除检索上下文冗余片段的多样性重排策略",
					gold2Body:  "当同一份长文档的相邻切片同时获得高分时，采用 MMR 重排算法可以惩罚高度相似的重复块，提升大模型参考证据的信息覆盖面。",
					nearMisses: []string{
						"基于发布时间的指数时间衰减 TimeDecay 加权策略，优先提升最新公告与时效性新闻排名。",
						"倒数排名融合 RRF 算法在多路召回合并中的常数 k=60 取值经验分析。",
						"基于语义相似度的滑动窗口重叠分块策略与父子文档索引回溯机制。",
					},
				},
				{
					suffix:     "rag_chunk_md",
					queryText:  "Markdown标题层级分块与表格转键值对KV切片在技术文档解析中的应用",
					gold1Title: "结构化技术文档分块：Markdown 标题树与表格 KV 化",
					gold1Kwd:   "Markdown标题分块 表格转KV 文档切片",
					gold1Body:  "针对 API 手册与配置文档，按 Markdown H1-H3 标题层级切分并保留面包屑路径可防止上下文断裂；将宽表转换为行级键值对（KV）文本能避免单元格错位导致召回失效。",
					gold2Title: "保留章节结构与表格语义的 RAG 预处理实践",
					gold2Body:  "固定字数切分经常把 Markdown 表格拦腰截断，改用标题感知分块配合表格转 KV 表达后，复杂规格参数查询的召回准确率显著提升。",
					nearMisses: []string{
						"法律条文与规章制度按条、款、项正则规则切分的递归分块器设计说明。",
						"PDF 扫描件版面分析 OCR 识别与多栏文本阅读顺序还原算法介绍。",
						"基于 BPE 与 SentencePiece 词表的纯 Go Token 计数器与上下文预算裁剪。",
					},
				},
				{
					suffix:     "rag_synonym_ner",
					queryText:  "RAGFlow词项权重计算如何结合TF-IDF、NER实体识别与WordNet同义词扩展",
					gold1Title: "RAGFlow 查询规划器：TF-IDF、NER 权重与同义词扩展机制",
					gold1Kwd:   "RAGFlow TF-IDF NER WordNet 同义词扩展",
					gold1Body:  "RAGFlow 查询规划器综合词频 TF-IDF、命名实体 NER 类别、词性 POS 与中文姓氏特征计算每个检索词权重，并借助本地同义词词典与 WordNet 3.0 生成加权布尔与近邻查询。",
					gold2Title: "中文检索词项加权与查询扩展核心实现剖析",
					gold2Body:  "通过识别股票代码、机构名与专业 NER 实体赋予更高权重，同时利用同义词表扩展核心语义子句并配合 minimum_should_match 过滤噪声，显著提升长问句召回质量。",
					nearMisses: []string{
						"基于大语言模型的 HyDE 假设性文档生成查询改写技术及其延迟开销评估。",
						"双数组字典树 Double-Array Trie 在中文分词词典内存映射加载中的性能优化。",
						"中英文混合文本全角转半角、繁体转简体与标点归一化预处理流水线。",
					},
				},
				{
					suffix:     "rag_eval_ndcg",
					queryText:  "信息检索评测指标Recall@K、MRR与NDCG@10在离线基准测试中的计算与区别",
					gold1Title: "信息检索离线评测指标指南：Recall@K、MRR 与 NDCG@10",
					gold1Kwd:   "Recall@K MRR NDCG@10 信息检索评测",
					gold1Body:  "Recall@K 衡量前 K 条粗排候选是否覆盖全部相关文档；MRR 聚焦首个相关文档的倒数排名；NDCG@10 结合分级相关性与对数位置折损，最适合评估多正例重排整体排序质量。",
					gold2Title: "构建 RAG 检索评测集与核心排序指标解读",
					gold2Body:  "在对比粗排引擎与重排器收益时，应同时观测 Recall@20 确保候选池不漏召，并用 MRR@10 和 NDCG@10 量化头部排序精准度。",
					nearMisses: []string{
						"RAG 端到端生成质量评估框架 RAGAS 中的忠实度 Faithfulness 与答案相关性指标。",
						"大语言模型在代码生成基准 HumanEval 与数学推理 GSM8K 上的评测方法。",
						"A/B 测试在线点击率 CTR 与转化率显著性检验 p-value 计算说明。",
					},
				},
			},
		},
		{
			name:        "dev_go_cpp",
			coreEntity:  "Go 1.22 cgo",
			altEntities: []string{"Rust FFI", "Python Cython", "Java JNI", "C++20 CMake"},
			coreTopic:   "静态库编译封装与并发内存安全",
			altTopics:   []string{"泛型与接口设计", "HTTP微服务网关", "垃圾回收GC调优", "单元测试竞态检测"},
			commonNoise: []string{"编译", "链接", "内存", "并发", "性能", "代码", "模块", "接口"},
			revProxPair: [2]string{"静态", "库"},
			longFiller:  "在高性能系统软件开发中，跨语言编译链接、并发内存安全与接口边界设计是保障代码库长期可维护性的关键。工程团队应当严格控制第三方依赖引入，借助静态检查、竞态检测与基准测试持续验证核心模块的性能与稳定性。",
			queries: []domainQuerySeed{
				{
					suffix:     "go_cgo_darwin",
					queryText:  "Go 1.22 cgo链接C++静态库macOS报duplicate library -lstdc++警告解决",
					gold1Title: "Go 1.22 cgo 封装 C++ 源码在 macOS 的链接警告修复",
					gold1Kwd:   "Go 1.22 cgo C++ duplicate library -lstdc++",
					gold1Body:  "在 macOS darwin 环境下使用 Go 1.22 cgo 直接编译 C++ 源码时，Go 工具链已自动链接 C++ 标准库，若在 LDFLAGS 中重复声明 -lstdc++ 会触发 ld duplicate library 警告，仅保留 -lm 即可消除。",
					gold2Title: "零外部构建依赖的 cgo 内联 C++ 编译实践",
					gold2Body:  "通过将 C++ 源码纳入 internal 隔离包并精简 darwin LDFLAGS 为 -lm，既避免了 CMake 依赖，又解决了新版 clang 链接器的重复标准库警告。",
					nearMisses: []string{
						"CGO_ENABLED=0 跨平台交叉编译纯 Go 静态二进制文件的 GOOS 与 GOARCH 参数设置。",
						"Linux musl libc 环境下静态链接 C++ 库时 libstdc++.a 路径缺失报错处理。",
						"Go 语言使用 sync.Pool 复用临时缓冲区降低高频序列化 GC 分配压力。",
					},
				},
				{
					suffix:     "go_atomic_reload",
					queryText:  "Go atomic.Pointer Swap配合原子引用计数实现词典热重载无锁Close",
					gold1Title: "Go atomic.Pointer 与引用计数实现安全无锁热重载",
					gold1Kwd:   "atomic.Pointer Swap 引用计数 热重载 Close",
					gold1Body:  "在封装底层 C++ 句柄的 Go 分词器中，通过 atomic.Pointer.Swap 原子切换新旧 Overlay 实例，并结合原子引用计数在最后一个读协程退出后安全释放 C++ 内存，可实现零锁竞争热更新。",
					gold2Title: "高并发读多写少场景下的 C++ 资源安全回收模式",
					gold2Body:  "相比全局 RWMutex，采用只读共享基座 Trie 加轻量 Overlay 并配合 atomic.Pointer.Swap 与引用计数 Close()，在百万 QPS 下也能避免热更新停顿与悬垂指针崩溃。",
					nearMisses: []string{
						"Go sync.Map 在键集合稳定且读多写少场景下的内部 dirty/read 双表工作原理。",
						"Go context.WithCancel 与 errgroup 在并发子任务优雅取消中的标准用法。",
						"Go runtime.SetFinalizer 终结器在非确定性垃圾回收下的资源泄漏隐患分析。",
					},
				},
				{
					suffix:     "go_pcre2_nonjit",
					queryText:  "Vendoring non-JIT 8-bit PCRE2 10.47 C source with PCRE2_EXPORT config.h",
					gold1Title: "Vendoring Minimal Non-JIT 8-bit PCRE2 10.47 for cgo",
					gold1Kwd:   "PCRE2 10.47 non-JIT PCRE2_EXPORT config.h",
					gold1Body:  "To eliminate system library dependencies when vendoring non-JIT 8-bit PCRE2 10.47 C sources under cgo, define PCRE2_EXPORT in config.h because upstream headers assume a build system supplies it.",
					gold2Title: "Self-Contained C++ Analyzer Compilation Without System PCRE2",
					gold2Body:  "Compiling minimal 8-bit PCRE2 without JIT avoids platform-specific assembly and lets go build produce portable binaries with zero external apt or brew libraries.",
					nearMisses: []string{
						"Go standard library regexp uses RE2 linear-time finite automata guaranteeing no catastrophic backtracking.",
						"Building PCRE2 with CMake and enabling SLJIT acceleration for high-throughput WAF rule engines.",
						"Comparing RE2, Hyperscan, and Oniguruma regex engines on UTF-8 log parsing workloads.",
					},
				},
				{
					suffix:     "go_122_compat",
					queryText:  "Go 1.22兼容性约束禁用iter.Seq与strings.FieldsSeq保持零第三方依赖",
					gold1Title: "Go 1.22 工具库兼容性规范与零依赖约束",
					gold1Kwd:   "Go 1.22 iter.Seq strings.FieldsSeq 零依赖",
					gold1Body:  "面向 Go 1.22 基线的底层基础库不得使用 Go 1.23/1.24 引入的 iter.Seq、range-over-func 及 strings.FieldsSeq，并保持 go.mod 零第三方 require 以降低下游集成冲突。",
					gold2Title: "基础库面向旧版本 Go 运行时的 API 演进纪律",
					gold2Body:  "严格锁定 Go 1.22 语法子集并仅依赖标准库，同时将 cgo 隔离在单一子包，确保其余纯 Go 包在 CGO_ENABLED=0 下可无痛交叉编译。",
					nearMisses: []string{
						"Go 1.23 新特性迭代器 iter.Seq2 与 slices.Collect 标准库函数使用示例。",
						"Go 1.22 修复 for range 循环变量共享语义及增强 net/http 路由通配符匹配。",
						"Go Module 私有仓库 GOPRIVATE 配置与校验和数据库 GOSUMDB 排障指南。",
					},
				},
				{
					suffix:     "go_race_detector",
					queryText:  "Go test -race竞态检测器原理与多线程共享C++ Worker池隔离",
					gold1Title: "Go -race 竞态检测与 cgo Worker 池并发安全实践",
					gold1Kwd:   "go test -race 竞态检测 Worker池 cgo",
					gold1Body:  "由于 Snowball 词干器等 C++ 状态对象非线程安全，通过固定大小的 Worker 池隔离每个 C++ 实例并在切换语种时重置状态，再以 go test -race 持续验证可彻底消除数据竞争。",
					gold2Title: "多语种分词器池化复用时的状态污染防范",
					gold2Body:  "在并发压测下启用 -race 检测，确保每个 pooled worker 在不同语言切换后清空重音折叠与词干状态缓存，避免跨请求结果污染。",
					nearMisses: []string{
						"Go pprof CPU 火焰图与堆内存 alloc_space 采样定位热点函数教程。",
						"Go fuzz 模糊测试编写指南：使用 f.Add 与 f.Fuzz 发现解析器边界 panic。",
						"ThreadSanitizer (TSan) 在纯 C++ 多线程程序中的数据竞争检测编译选项。",
					},
				},
			},
		},
		{
			name:        "ecommerce_hw",
			coreEntity:  "iPhone15ProMax",
			altEntities: []string{"华为Mate60Pro", "小米14Ultra", "三星S24Ultra", "OPPOFindX7"},
			coreTopic:   "旗舰手机影像拍照与续航评测",
			altTopics:   []string{"芯片散热功耗", "屏幕护眼调光", "卫星通信功能", "快充协议兼容"},
			commonNoise: []string{"手机", "评测", "版本", "性能", "对比", "体验", "参数", "屏幕"},
			revProxPair: [2]string{"拍照", "续航"},
			longFiller:  "本次年度旗舰智能手机横向对比评测涵盖了工业设计、屏幕素质、影像模组、处理器性能释放与日常续航充电体验。我们模拟了真实用户的多场景使用习惯，在统一亮度与网络环境下记录各项客观测试参数以供选购参考。",
			queries: []domainQuerySeed{
				{
					suffix:     "ec_iphone_mate",
					queryText:  "iPhone15ProMax 256GB与华为Mate60Pro影像拍照长焦续航对比评测",
					gold1Title: "iPhone15ProMax 256GB 与华为 Mate60Pro 拍照续航深度对比",
					gold1Kwd:   "iPhone15ProMax 256GB Mate60Pro 拍照 续航",
					gold1Body:  "实测对比 iPhone15ProMax 256GB 与华为 Mate60Pro：前者 5 倍四重反射棱镜长焦视频防抖领先且重度续航多出约 45 分钟，后者长焦微距与暗光人像算法表现突出。",
					gold2Title: "双旗舰影像与五小时重度续航实测报告",
					gold2Body:  "在连续录像、游戏与社交混合测试中，iPhone15ProMax 256GB 版本剩余电量略胜华为 Mate60Pro，两款机型的拍照风格分别偏向写实自然与高对比度直出。",
					nearMisses: []string{
						"iPhone15 标准版与 iPhone15Plus 128GB 选购指南：无高刷屏但续航表现均衡。",
						"华为 Mate60Pro 天通卫星通话功能在无地面基站高原地区的信号搜星实测。",
						"小米14Ultra 与三星 S24Ultra 一英寸大底主摄夜景拍照样张横向对比。",
					},
				},
				{
					suffix:     "ec_order_ship",
					queryText:  "电商订单已付款超过48小时一直显示待发货仓库核验与超时赔付规则",
					gold1Title: "订单支付后一直显示待发货的原因与超时赔付说明",
					gold1Kwd:   "已付款 待发货 48小时 超时赔付",
					gold1Body:  "若您的订单已付款但页面一直显示待发货，通常处于仓库波次打包或跨境清关核验阶段；普通现货商品超过 48 小时未揽收更新，可申请平台延迟发货违约金赔付。",
					gold2Title: "买家发货时效保障与物流揽收异常自助处理",
					gold2Body:  "付款成功后系统会在承诺时效内同步物流单号，如遇大促爆仓导致待发货状态停滞超 48 小时，点击催发货即可触发客服介入与自动赔付。",
					nearMisses: []string{
						"订单显示已签收但实际未收到包裹时的快递底单申诉与退款流程。",
						"七日无理由退货运费险理赔条件及上门取件免垫付操作指南。",
						"预售定金订单尾款支付时间窗口与未按期支付尾款的定金规则。",
					},
				},
				{
					suffix:     "ec_battery_4c",
					queryText:  "新能源汽车磷酸铁锂电池285Wh/kg能量密度4C快充10%-80%充电14.5分钟",
					gold1Title: "新一代 4C 超充动力电池包实测：14.5 分钟补能 10%-80%",
					gold1Kwd:   "285Wh/kg 4C快充 14.5分钟 动力电池",
					gold1Body:  "实车桩测数据显示，搭载 285Wh/kg 高能量密度电芯的 800V 平台车型支持 4C 快充，电量从 10% 充至 80% 仅需 14.5 分钟，同时液冷板将电芯温差控制在 3℃ 以内。",
					gold2Title: "800V 高压快充平台热管理与补能效率评测",
					gold2Body:  "在 480kW 液冷超充桩环境下，该电池包峰值倍率达到 4C，14.5 分钟即可完成 10%-80% 区间补能，大幅缓解长途高速出行里程焦虑。",
					nearMisses: []string{
						"家用 7kW 交流慢充桩安装报装流程、电表申请与峰谷电价预约充电设置。",
						"冬季零下二十度纯电动车热泵空调制热能耗与续航达成率实测报告。",
						"插电式混动车型馈电油耗测试与高速直驱工况动力平顺性评价。",
					},
				},
				{
					suffix:     "ec_cnc_grade_a",
					queryText:  "多工位CNC五轴数控加工中心A级定位精度微米级验收标准",
					gold1Title: "多工位 CNC 五轴加工中心 A 级精度验收规范",
					gold1Kwd:   "多工位 CNC 加工中心 A级精度 微米级",
					gold1Body:  "本验收规范规定了多工位 CNC 五轴联动数控加工中心达到 A 级定位精度（微米级重复定位公差 ±0.005mm）所需的激光干涉仪检测流程、主轴热伸长补偿与试切件检验标准。",
					gold2Title: "高端数控机床几何精度与动态切削验收手册",
					gold2Body:  "交付多工位 CNC 加工中心时，须在恒温车间完成满载热机并逐轴标定反向间隙，实测指标全部满足 A 级精度标准方可签署终验报告。",
					nearMisses: []string{
						"三轴立式普通加工中心日常导轨润滑保养与冷却液浓度点检表。",
						"工业机器人六轴焊接工作站示教编程与焊缝视觉跟踪系统调试。",
						"SMT 自动贴片机 0402 贴片元件回流焊温度曲线设定与虚焊排查。",
					},
				},
				{
					suffix:     "ec_coupon_stack",
					queryText:  "大促满300减50跨店满减叠加8.8折会员券实付金额分摊退款规则",
					gold1Title: "平台跨店满减与 8.8 折会员券叠加及部分退款规则",
					gold1Kwd:   "满300减50 8.8折 叠加 部分退款",
					gold1Body:  "大促期间跨店满 300 减 50 与满 1000 减 180 可平行叠加 8.8 折会员权益；若凑单后申请部分商品退款，优惠金额按各子订单原价比例分摊扣减，仅退还对应实付金额。",
					gold2Title: "凑单满减拆分退货时的优惠券退还与实付核算说明",
					gold2Body:  "消费者同时使用满减与 8.8 折券下单后，单件退货不会影响剩余商品已享折扣，但已消耗的限领品类券在部分退款时不予退回。",
					nearMisses: []string{
						"商家报名双十一官方立减活动的价格保护校验与最低成交价计算口径。",
						"跨境保税仓直邮商品综合税率计算及个人年度两万六千元免税额度查询。",
						"企业采购增值税专用发票开票抬头修改与红字冲销流程说明。",
					},
				},
			},
		},
		{
			name:        "hr_enterprise",
			coreEntity:  "企业人事制度",
			altEntities: []string{"财务报销制度", "差旅管理制度", "信息安全制度", "行政办公制度"},
			coreTopic:   "带薪年假折算与OKR绩效评审",
			altTopics:   []string{"试用期转正评估", "加班调休审批", "股票期权归属", "内部转岗流程"},
			commonNoise: []string{"员工", "公司", "制度", "申请", "审批", "流程", "管理", "标准"},
			revProxPair: [2]string{"折算", "工资"},
			longFiller:  "为规范公司内部人力资源管理与行政审批流程，保障员工合法权益并提升组织运营效率，特制定本企业管理制度。全体员工在提交各类考勤、休假、绩效与报销申请时，应当严格按照系统审批流程如实填报相关信息并遵循部门分级审批权限。",
			queries: []domainQuerySeed{
				{
					suffix:     "hr_annual_leave",
					queryText:  "员工未休完的法定年假年底能不能按300%折算工资发放",
					gold1Title: "员工考勤与带薪年假管理制度（含未休假折算标准）",
					gold1Kwd:   "员工年假 未休完 折算工资 300%",
					gold1Body:  "正式员工当年未休完的法定带薪年假，确因工作安排无法补休且经员工本人书面同意的，年底按日工资标准的 300%（含已发正常工资）折算发放未休年假补偿工资。",
					gold2Title: "法定年休假跨年清零与现金折算问答",
					gold2Body:  "公司优先鼓励员工在年内休完法定年假；因项目紧急未能安排休假的，经 HR 与部门负责人审批后，次年一月随薪资发放未休年假折算工资。",
					nearMisses: []string{
						"员工病假期间医疗期计算标准及三级医院诊断证明提交审批流程。",
						"公司福利年假（非国家法定部分）每年年底自动清零，不可顺延亦不折算现金工资。",
						"员工婚假、产假、陪产假与育儿假天数标准及系统请假附件要求。",
					},
				},
				{
					suffix:     "hr_okr_2026q1",
					queryText:  "2026年Q1季度OKR评审会议重要通知与材料提交入口",
					gold1Title: "2026年Q1 OKR 季度评审重要通知",
					gold1Kwd:   "2026 Q1 OKR 评审 重要通知",
					gold1Body:  "重要通知：请各研发与产品部门于周五前上传 2026 年 Q1 OKR 复盘与 Q2 目标草案，准时参加季度 OKR 评审会议，模板材料详见内部文档 https://example.com/okr 。",
					gold2Title: "季度目标对齐与 OKR 复盘评分操作指引",
					gold2Body:  "2026 年第一季度 OKR 评审重点围绕核心 KR 达成度与跨团队依赖对齐展开，会前需完成自评打分并在内部文档系统归档。",
					nearMisses: []string{
						"2025年Q4年度绩效校准与年终奖金系数分配方案内部通知。",
						"研发团队双周敏捷迭代 Sprint 评审会与回顾会标准议程模板。",
						"新员工入职 30/60/90 天试用期目标设定与导师辅导评估表。",
					},
				},
				{
					suffix:     "hr_gov_audit",
					queryText:  "中央企业国有资产监督管理委员会内部审计工作指导意见与风险防控",
					gold1Title: "关于加强中央企业内部审计工作的指导意见",
					gold1Kwd:   "国有资产 监督管理 内部审计 风险防控",
					gold1Body:  "国务院国有资产监督管理委员会印发关于加强中央企业内部审计工作的指导意见，要求健全董事会审计委员会机制，强化重大投资与境外资产风险防控体系。",
					gold2Title: "央企内部审计整改闭环与治理效能提升要点",
					gold2Body:  "各中央企业需围绕国有资产保值增值目标，推动内部审计监督全覆盖，将审计发现问题整改情况纳入领导班子年度考核。",
					nearMisses: []string{
						"上市公司外部会计师事务所年度财务报表审计轮换年限规定。",
						"企业日常费用报销合规抽查与增值税发票真伪查验操作规范。",
						"集团信息系统等保三级安全审计日志留存六个月的技术要求。",
					},
				},
				{
					suffix:     "hr_tw_ukey",
					queryText:  "請問臺灣銀行企業網銀Ｕ盾驅動程式安裝與憑證初始化步驟",
					gold1Title: "台湾银行企业网银 U 盾驱动程序安装与初始化手册",
					gold1Kwd:   "台湾银行 企业网银 U盾 驱动程序",
					gold1Body:  "使用台湾银行企业网银前，请先从官网下载安全控件与 U 盾驱动程序并完成安装，插入 USB Key 后输入初始 PIN 码完成数字证书初始化即可办理对公转账。",
					gold2Title: "企业网银安全控件与 USB Key 证书更新排障指南",
					gold2Body:  "若浏览器无法识别台湾银行企业网银 U 盾，请检查驱动程序服务是否启动，并重新执行安全控件安装与证书链修复。",
					nearMisses: []string{
						"个人手机银行指纹人脸生物识别登录开启与单日转账限额调整说明。",
						"企业对公账户开户许可证变更与银行预留印鉴更换柜面办理材料清单。",
						"macOS 系统安装未知开发者软件提示无法验证时的隐私与安全性放行步骤。",
					},
				},
				{
					suffix:     "hr_accent_diacritics",
					queryText:  "résumés cafés naïve PostgreSQL unicode text configuration",
					gold1Title: "Accented Unicode Text Configuration in PostgreSQL",
					gold1Kwd:   "résumés cafés naïve PostgreSQL",
					gold1Body:  "Storing and searching accented tokens like résumés, cafés, and naïve cleanly requires explicit PostgreSQL text search configuration and deciding whether unaccent folding is desired.",
					gold2Title: "Preserving vs Folding Diacritics in Multilingual Full-Text Search",
					gold2Body:  "When indexing French loanwords such as résumés and cafés alongside English resumes, preserving diacritics avoids false collisions unless language-specific folding is configured.",
					nearMisses: []string{
						"Writing effective software engineering resumes for backend developer job interviews.",
						"Best specialty coffee cafes in Tokyo and Osaka with Wi-Fi for remote work.",
						"Naive Bayes text classification baseline implemented in scikit-learn.",
					},
				},
			},
		},
		{
			name:        "sec_net",
			coreEntity:  "零信任安全架构",
			altEntities: []string{"边界防火墙", "WAF应用防护", "SIEM日志审计", "DLP数据防泄漏"},
			coreTopic:   "等级保护与密钥认证安全",
			altTopics:   []string{"漏洞扫描修复", "供应链SBOM", "容器镜像签名", "应急响应溯源"},
			commonNoise: []string{"安全", "系统", "防护", "策略", "审计", "认证", "风险", "加密"},
			revProxPair: [2]string{"数据", "加密"},
			longFiller:  "面对日益复杂的网络攻击态势，企业信息安全建设应当覆盖终端、网络、应用与数据全链路防护。安全运营团队需落实最小权限认证、全量日志审计与周期性风险评估策略，确保核心业务系统持续满足合规监管与安全防护基线。",
			queries: []domainQuerySeed{
				{
					suffix:     "sec_dengbao3",
					queryText:  "网络安全等级保护三级入侵检测日志审计与同城双活异地容灾要求",
					gold1Title: "网络安全等级保护三级技术要求与容灾基线",
					gold1Kwd:   "等保三级 入侵检测 日志审计 同城双活 异地容灾",
					gold1Body:  "网络安全等级保护基本要求规定，第三级信息系统须部署网络入侵检测、集中日志审计（留存不少于六个月）及加密传输机制，并建立同城双活与异地容灾备份能力。",
					gold2Title: "等保三级测评高频不符合项整改清单",
					gold2Body:  "信息系统通过等保三级测评的关键在于补齐边界入侵检测告警、三权分立审计日志与跨地域容灾切换演练记录。",
					nearMisses: []string{
						"网络安全等级保护二级基础防护要求：适合一般内部办公系统，不强制要求异地实时容灾。",
						"ISO 27001 信息安全管理体系认证审核流程与文件化控制措施清单。",
						"个人终端防病毒软件安装与强口令定期更换员工安全意识培训材料。",
					},
				},
				{
					suffix:     "sec_smart_contract",
					queryText:  "区块链智能合约重入攻击Reentrancy与整数溢出审计防护模式",
					gold1Title: "区块链智能合约安全审计：重入攻击与整数溢出防护",
					gold1Kwd:   "智能合约 重入攻击 Reentrancy 整数溢出",
					gold1Body:  "智能合约安全审计中，防范重入攻击（Reentrancy）应严格遵循 Checks-Effects-Interactions 编码模式并叠加 ReentrancyGuard 互斥锁；Solidity 0.8+ 默认内置算术溢出检查。",
					gold2Title: "DeFi 协议常见高危漏洞复盘与形式化验证实践",
					gold2Body:  "历史上多起千万美元级合约被盗均源于外部回调触发重入攻击，审计时需重点检查余额扣减顺序及 unchecked 代码块中的整数溢出边界。",
					nearMisses: []string{
						"Web 应用常见 OWASP Top 10 漏洞：SQL 注入、XSS 跨站脚本与 CSRF 伪造防护。",
						"联盟链 Hyperledger Fabric 通道隔离与背书策略配置操作指南。",
						"硬件冷钱包助记词离线保管与多重签名国库审批流程规范。",
					},
				},
				{
					suffix:     "sec_oauth_pkce",
					queryText:  "OAuth2.0授权码模式PKCE防拦截机制code_verifier与code_challenge校验",
					gold1Title: "OAuth 2.0 授权码模式 PKCE (RFC 7636) 安全加固详解",
					gold1Kwd:   "OAuth2.0 PKCE code_verifier code_challenge",
					gold1Body:  "针对移动 App 与 SPA 前端等公开客户端，OAuth 2.0 授权码模式必须启用 PKCE：客户端生成随机 code_verifier 并发送其 SHA256 哈希 code_challenge，换取 Token 时由授权服务器核验防止授权码劫持。",
					gold2Title: "为何 OAuth 2.1 全面废弃隐式模式并强制要求 PKCE",
					gold2Body:  "PKCE 机制通过动态绑定授权请求与令牌兑换请求，即使攻击者在重定向 URI 截获授权码也无法伪造原始 code_verifier。",
					nearMisses: []string{
						"JWT 访问令牌 RS256 非对称签名校验与 JWKS 公钥自动轮换实现。",
						"企业内部 SAML 2.0 单点登录 SSO 与 LDAP 目录同步集成步骤。",
						"API 网关基于令牌桶算法的租户级限流与防刷策略配置。",
					},
				},
				{
					suffix:     "sec_kms_s3",
					queryText:  "AWS S3开启SSE-KMS加密后预签名URL报SignatureDoesNotMatch排查",
					gold1Title: "AWS S3 SSE-KMS 预签名 URL 报 SignatureDoesNotMatch 排障",
					gold1Kwd:   "AWS S3 SSE-KMS 预签名URL SignatureDoesNotMatch",
					gold1Body:  "当 S3 桶启用 SSE-KMS 默认加密后生成预签名上传 URL，客户端 PUT 请求头必须与签名时一致地携带 x-amz-server-side-encryption 及 kms-key-id，否则会返回 SignatureDoesNotMatch 错误。",
					gold2Title: "对象存储 KMS 服务端加密与客户端直传签名一致性的坑",
					gold2Body:  "排查 S3 预签名 URL 403 SignatureDoesNotMatch 时，优先比对 CanonicalHeaders 中是否遗漏 SSE-KMS 相关请求头或 IAM 角色缺少 kms:GenerateDataKey 权限。",
					nearMisses: []string{
						"AWS S3 生命周期规则自动将 90 天冷数据归档至 Glacier Deep Archive 成本优化。",
						"CloudFront CDN 配合 S3 源站访问控制 OAC 防止绕过缓存直接访问桶对象。",
						"MinIO 私有对象存储多节点纠删码部署与桶策略只读分享配置。",
					},
				},
				{
					suffix:     "sec_tls13_ocsp",
					queryText:  "Nginx配置TLS 1.3与OCSP Stapling后iOS Safari提示证书链不完整修复",
					gold1Title: "Nginx TLS 1.3 与 OCSP Stapling 证书链不完整故障修复",
					gold1Kwd:   "Nginx TLS 1.3 OCSP Stapling 证书链不完整",
					gold1Body:  "Nginx 启用 TLS 1.3 与 OCSP Stapling 时，ssl_certificate 必须指向包含服务器证书与完整中间 CA 证书的 fullchain.pem，同时配置 ssl_trusted_certificate，否则 iOS Safari 会因缺失中间证书拦截连接。",
					gold2Title: "HTTPS 握手证书链补全与 ssl_stapling_verify 校验实践",
					gold2Body:  "桌面浏览器常缓存中间证书导致测试看似正常，而 iOS Safari 校验严格；使用 openssl s_client 检查验证链深度并合并 fullchain 即可解决。",
					nearMisses: []string{
						"Nginx 反向代理 gRPC 服务配置 grpc_pass 与 HTTP/2 502 Bad Gateway 排障。",
						"Let's Encrypt Certbot 自动化续签通配符泛域名证书 DNS-01 插件配置。",
						"Nginx limit_req_zone 漏桶限流与真实客户端 IP X-Forwarded-For 透传设置。",
					},
				},
			},
		},
	}

	var docs []corpusDoc
	var evalQueries []deepEvalQuery
	docSeq := 0

	nextID := func(prefix string) string {
		docSeq++
		return fmt.Sprintf("%s_%04d", prefix, docSeq)
	}

	for _, ds := range seeds {
		var domainHardNegs []string

		// 1. Gold docs + near-miss hard negatives for each of the 5 queries in this domain.
		for _, qs := range ds.queries {
			g1ID := nextID(ds.name + "_gold1_" + qs.suffix)
			g2ID := nextID(ds.name + "_gold2_" + qs.suffix)

			docs = append(docs, corpusDoc{
				id:           g1ID,
				title:        qs.gold1Title,
				importantKwd: qs.gold1Kwd,
				content:      qs.gold1Body,
			})
			docs = append(docs, corpusDoc{
				id:      g2ID,
				title:   qs.gold2Title,
				content: qs.gold2Body, // intentionally NO importantKwd to test content recall!
			})

			var qHardNegs []string
			for k, nm := range qs.nearMisses {
				nmID := nextID(fmt.Sprintf("%s_nm_%s_%d", ds.name, qs.suffix, k))
				docs = append(docs, corpusDoc{
					id:      nmID,
					title:   fmt.Sprintf("%s 相关专题说明 %d", ds.coreEntity, k+1),
					content: nm,
				})
				qHardNegs = append(qHardNegs, nmID)
				domainHardNegs = append(domainHardNegs, nmID)
			}

			evalQueries = append(evalQueries, deepEvalQuery{
				id:         ds.name + "/" + qs.suffix,
				domain:     ds.name,
				text:       qs.queryText,
				goldIDs:    []string{g1ID, g2ID},
				primaryID:  g1ID,
				hardNegIDs: qHardNegs,
			})
		}

		// 2. Long keyword-stuffed boilerplate distractors (35 docs per domain = 280 docs)
		// Specifically designed to stress-test ts_rank (no IDF / weak length norm) vs bm25!
		for i := 0; i < 35; i++ {
			altEnt := ds.altEntities[i%len(ds.altEntities)]
			altTop := ds.altTopics[i%len(ds.altTopics)]
			noiseBurst := strings.Join(ds.commonNoise, " ")
			// Repeat boilerplate 2-4 times to create realistic 400-900 char docs with high TF of common words.
			repeats := 2 + (i % 3)
			var body strings.Builder
			body.WriteString(fmt.Sprintf("本文全面介绍 %s 在 %s 场景下的综合%s方案。", altEnt, altTop, ds.commonNoise[i%len(ds.commonNoise)]))
			for r := 0; r < repeats; r++ {
				body.WriteString(" ")
				body.WriteString(ds.longFiller)
				body.WriteString(" 核心关注词：")
				body.WriteString(noiseBurst)
				body.WriteString("。")
			}
			id := nextID(ds.name + "_longnoise")
			docs = append(docs, corpusDoc{
				id:      id,
				title:   fmt.Sprintf("%s %s 综合管理规范第%d版", altEnt, altTop, i+1),
				content: body.String(),
			})
			domainHardNegs = append(domainHardNegs, id)
		}

		// 3. Entity-collision & partial-clause distractors (45 docs per domain = 360 docs)
		// Share coreEntity + 1-2 common keywords without answering any specific query.
		for i := 0; i < 45; i++ {
			altTop := ds.altTopics[i%len(ds.altTopics)]
			n1 := ds.commonNoise[i%len(ds.commonNoise)]
			n2 := ds.commonNoise[(i+3)%len(ds.commonNoise)]
			id := nextID(ds.name + "_partial")
			docs = append(docs, corpusDoc{
				id:      id,
				title:   fmt.Sprintf("%s %s %s指南 #%d", ds.coreEntity, altTop, n1, i+1),
				content: fmt.Sprintf("针对 %s 业务中的 %s 需求，本手册梳理了常规%s流程与%s检查清单（修订编号 %d），适用于日常巡检与新人培训。", ds.coreEntity, altTop, n1, n2, 2020+(i%6)),
			})
			domainHardNegs = append(domainHardNegs, id)
		}

		// 4. Reversed-order proximity & far-apart distractors (10 docs per domain = 80 docs)
		for i := 0; i < 10; i++ {
			a, b := ds.revProxPair[0], ds.revProxPair[1]
			id := nextID(ds.name + "_revprox")
			var text string
			if i%2 == 0 {
				// Reversed order within slop=1: FTS5 NEAR matches, PG ordered <N> rejects!
				text = fmt.Sprintf("关于 %s 与 %s 相关话题的补充说明：先讨论 %s 的常规 %s，再提及前置流程，编号 %d。", ds.coreEntity, ds.coreTopic, b, a, i+1)
			} else {
				// Same order but far apart (>6 tokens): both proximity expressions reject!
				text = fmt.Sprintf("%s 专题中提到的 %s 需要经过多轮离线评审与灰度验证和跨部门联合审批之后才涉及 %s 环节，编号 %d。", ds.coreEntity, a, b, i+1)
			}
			docs = append(docs, corpusDoc{
				id:      id,
				title:   fmt.Sprintf("%s 专项补充记录 %d", ds.coreEntity, i+1),
				content: text,
			})
		}

		// 5. Generic cross-domain background docs (25 docs per domain = 200 docs)
		// Builds realistic corpus-wide IDF distribution (~1,100+ total docs).
		for i := 0; i < 25; i++ {
			altEnt := ds.altEntities[i%len(ds.altEntities)]
			altTop := ds.altTopics[(i+1)%len(ds.altTopics)]
			id := nextID(ds.name + "_bg")
			docs = append(docs, corpusDoc{
				id:      id,
				title:   fmt.Sprintf("行业动态简报：%s 与 %s 年度回顾 %d", altEnt, altTop, i+1),
				content: fmt.Sprintf("本季度行业调研覆盖了 %s 领域的 %s 实践趋势，参与调研的 %d 家机构普遍认为标准化建设与成本控制仍是下一阶段重点。", altEnt, altTop, 20+i*3),
			})
		}

		_ = domainHardNegs
	}

	return docs, evalQueries
}

type retrievalMetrics struct {
	queries         int
	fullParityExact int
	fullJaccSum     float64
	top10JaccSum    float64
	top20JaccSum    float64
	pgRecall5       float64
	pgRecall10      float64
	pgRecall20      float64
	pgRecall50      float64
	ftsRecall5      float64
	ftsRecall10     float64
	ftsRecall20     float64
	ftsRecall50     float64
	pgCoarseMRR10   float64
	ftsCoarseMRR10  float64
	pgCoarseNDCG10  float64
	ftsCoarseNDCG10 float64
	pgRerankTop1    int
	ftsRerankTop1   int
	pgRerankMRR10   float64
	ftsRerankMRR10  float64
	pgRerankNDCG10  float64
	ftsRerankNDCG10 float64
	pgAvgHits       float64
	ftsAvgHits      float64
	divergences     []string
}

func TestDeepCorpusHardNegativeRecallAndTopKParity(t *testing.T) {
	st := initScenarioStack(t)
	pgRun := newPGRunner(t)
	sqRun := newSQLiteRunner(t)

	rawDocs, evalQueries := buildDeepCorpusAndQueries()
	t.Logf("built deep evaluation corpus: %d documents across 10 domains, %d evaluation queries", len(rawDocs), len(evalQueries))

	docs := make([]corpusDoc, len(rawDocs))
	docByID := make(map[string]corpusDoc, len(rawDocs))
	for i, d := range rawDocs {
		d.importantKwd = st.contentCut(d.importantKwd)
		d.questionTks = st.contentCut(d.questionTks)
		d.titleTks = st.contentCut(d.title)
		d.contentLtks = st.contentCut(d.content)
		d.contentSmLtks = st.contentSmCut(d.content)
		docs[i] = d
		docByID[d.id] = d
	}

	fields := []query.FieldBoost{
		{Name: "important_kwd", Boost: 30},
		{Name: "question_tks", Boost: 20},
		{Name: "title_tks", Boost: 10},
		{Name: "content_ltks", Boost: 2},
		{Name: "content_sm_ltks", Boost: 1},
	}
	ftsCols := []string{"important_kwd", "question_tks", "title_tks", "content_ltks", "content_sm_ltks"}

	var pgSQL strings.Builder
	pgSQL.WriteString("CREATE TEMP TABLE deep_docs (id text PRIMARY KEY, tsv tsvector);\n")
	for _, d := range docs {
		pgSQL.WriteString(fmt.Sprintf(`INSERT INTO deep_docs VALUES (%s,
  setweight(to_tsvector('simple', %s), 'A') ||
  setweight(to_tsvector('simple', %s), 'B') ||
  setweight(to_tsvector('simple', %s), 'C') ||
  setweight(to_tsvector('simple', %s || ' ' || %s), 'D')
);
`, sqlQuote(d.id), sqlQuote(d.importantKwd), sqlQuote(d.questionTks), sqlQuote(d.titleTks), sqlQuote(d.contentLtks), sqlQuote(d.contentSmLtks)))
	}
	pgSQL.WriteString("CREATE INDEX idx_deep_docs_tsv ON deep_docs USING GIN (tsv);\n")

	var sqSQL strings.Builder
	// Note: using default unicode61 here to expose real-world diacritic behavior as well.
	sqSQL.WriteString("CREATE VIRTUAL TABLE deep_fts USING fts5(id UNINDEXED, important_kwd, question_tks, title_tks, content_ltks, content_sm_ltks, tokenize='unicode61');\n")
	for _, d := range docs {
		sqSQL.WriteString(fmt.Sprintf("INSERT INTO deep_fts VALUES (%s, %s, %s, %s, %s, %s);\n",
			sqlQuote(d.id), sqlQuote(d.importantKwd), sqlQuote(d.questionTks), sqlQuote(d.titleTks), sqlQuote(d.contentLtks), sqlQuote(d.contentSmLtks)))
	}

	type runItem struct {
		q    deepEvalQuery
		mode string
		plan query.Plan
	}
	var items []runItem

	for _, q := range evalQueries {
		plan := st.planner.Build(q.text)
		pgQ := pg.Translate(plan, pg.Config{Fields: fields})
		ftsQ := fts5.Translate(plan, fts5.Config{Columns: ftsCols, Fields: fields})
		rankArr := pg.FormatRankWeights(pgQ.RankWeights)
		bm25Args := formatBM25Weights("deep_fts", ftsQ.ColumnWeights)

		// Mode 1: Simple (returns full ranked list so we can measure full parity AND Top-5/10/20/50 cutoffs)
		sIdx := len(items)
		items = append(items, runItem{q: q, mode: "simple", plan: plan})
		pgSimple := pg.Simple(plan)
		ftsSimple := fts5.Simple(plan, fts5.Config{})
		pgSQL.WriteString(fmt.Sprintf(
			"SELECT 'R', %d, id, ts_rank(%s::float4[], tsv, to_tsquery('simple', %s), 1) AS rk FROM deep_docs WHERE tsv @@ to_tsquery('simple', %s) ORDER BY rk DESC, id ASC;\n",
			sIdx, sqlQuote(rankArr), sqlQuote(pgSimple), sqlQuote(pgSimple),
		))
		sqSQL.WriteString(fmt.Sprintf(
			"SELECT 'R', %d, id, %s AS rk FROM deep_fts WHERE deep_fts MATCH %s ORDER BY rk ASC, id ASC;\n",
			sIdx, bm25Args, sqlQuote(ftsSimple),
		))

		// Mode 2: Enhanced (MinMatch + Groups + Proximity + Synonyms)
		eIdx := len(items)
		items = append(items, runItem{q: q, mode: "enhanced", plan: plan})
		var groupPreds []string
		for _, g := range pgQ.Groups {
			groupPreds = append(groupPreds, fmt.Sprintf("(tsv @@ to_tsquery('simple', %s))::int", sqlQuote(g)))
		}
		var unionParts []string
		for _, g := range ftsQ.Groups {
			unionParts = append(unionParts, fmt.Sprintf("SELECT rowid FROM deep_fts WHERE deep_fts MATCH %s", sqlQuote(g)))
		}
		pgSQL.WriteString(fmt.Sprintf(
			"SELECT 'R', %d, id, ts_rank(%s::float4[], tsv, to_tsquery('simple', %s), 1) AS rk FROM deep_docs WHERE tsv @@ to_tsquery('simple', %s) AND (%s) >= %d ORDER BY rk DESC, id ASC;\n",
			eIdx, sqlQuote(rankArr), sqlQuote(pgQ.TSQuery), sqlQuote(pgQ.TSQuery), strings.Join(groupPreds, " + "), pgQ.MinHits,
		))
		sqSQL.WriteString(fmt.Sprintf(
			"WITH h(rid) AS (%s), passed(rid) AS (SELECT rid FROM h GROUP BY rid HAVING count(*) >= %d) SELECT 'R', %d, deep_fts.id, %s AS rk FROM deep_fts JOIN passed ON deep_fts.rowid = passed.rid WHERE deep_fts MATCH %s ORDER BY rk ASC, deep_fts.id ASC;\n",
			strings.Join(unionParts, " UNION ALL "), ftsQ.MinHits, eIdx, bm25Args, sqlQuote(ftsQ.MatchExpr),
		))
	}

	pgOut, err := pgRun.exec(pgSQL.String())
	if err != nil {
		t.Fatalf("live PG deep corpus query failed: %v", err)
	}
	sqOut, err := sqRun.exec(sqSQL.String())
	if err != nil {
		t.Fatalf("live SQLite FTS5 deep corpus query failed: %v", err)
	}

	pgHits := parseEngineResults(t, pgOut)
	sqHits := parseEngineResults(t, sqOut)

	byMode := map[string]*retrievalMetrics{
		"simple":   {},
		"enhanced": {},
	}

	for idx, it := range items {
		m := byMode[it.mode]
		m.queries++
		pgIDs := pgHits[idx]
		sqIDs := sqHits[idx]
		m.pgAvgHits += float64(len(pgIDs))
		m.ftsAvgHits += float64(len(sqIDs))

		fullJacc := tokenJaccard(pgIDs, sqIDs)
		top10Jacc := tokenJaccard(topK(pgIDs, 10), topK(sqIDs, 10))
		top20Jacc := tokenJaccard(topK(pgIDs, 20), topK(sqIDs, 20))
		m.fullJaccSum += fullJacc
		m.top10JaccSum += top10Jacc
		m.top20JaccSum += top20Jacc
		if fullJacc == 1.0 {
			m.fullParityExact++
		} else {
			pgOnly, ftsOnly := setDiff(pgIDs, sqIDs)
			m.divergences = append(m.divergences, fmt.Sprintf(
				"  [%s] fullJacc=%.3f top20Jacc=%.3f pgHits=%d ftsHits=%d pgOnly=%v ftsOnly=%v",
				it.q.id, fullJacc, top20Jacc, len(pgIDs), len(sqIDs), truncateSlice(pgOnly, 4), truncateSlice(ftsOnly, 4),
			))
		}

		goldSet := toStringSet(it.q.goldIDs)
		m.pgRecall5 += recallAtK(pgIDs, goldSet, 5)
		m.pgRecall10 += recallAtK(pgIDs, goldSet, 10)
		m.pgRecall20 += recallAtK(pgIDs, goldSet, 20)
		m.pgRecall50 += recallAtK(pgIDs, goldSet, 50)
		m.ftsRecall5 += recallAtK(sqIDs, goldSet, 5)
		m.ftsRecall10 += recallAtK(sqIDs, goldSet, 10)
		m.ftsRecall20 += recallAtK(sqIDs, goldSet, 20)
		m.ftsRecall50 += recallAtK(sqIDs, goldSet, 50)

		m.pgCoarseMRR10 += mrrAtK(pgIDs, goldSet, 10)
		m.ftsCoarseMRR10 += mrrAtK(sqIDs, goldSet, 10)
		m.pgCoarseNDCG10 += ndcgAtK(pgIDs, goldSet, it.q.primaryID, 10)
		m.ftsCoarseNDCG10 += ndcgAtK(sqIDs, goldSet, it.q.primaryID, 10)

		// Realistic production pipeline: truncate coarse candidates at Top-20, then TokenScorer rerank!
		scorer := score.NewTokenScorerFromPlan(it.plan, score.TokenScoreConfig{})
		pgTop20Reranked := rerankIDsByScore(scorer, topK(pgIDs, 20), docByID)
		ftsTop20Reranked := rerankIDsByScore(scorer, topK(sqIDs, 20), docByID)

		if len(pgTop20Reranked) > 0 && pgTop20Reranked[0] == it.q.primaryID {
			m.pgRerankTop1++
		}
		if len(ftsTop20Reranked) > 0 && ftsTop20Reranked[0] == it.q.primaryID {
			m.ftsRerankTop1++
		}
		m.pgRerankMRR10 += mrrAtK(pgTop20Reranked, goldSet, 10)
		m.ftsRerankMRR10 += mrrAtK(ftsTop20Reranked, goldSet, 10)
		m.pgRerankNDCG10 += ndcgAtK(pgTop20Reranked, goldSet, it.q.primaryID, 10)
		m.ftsRerankNDCG10 += ndcgAtK(ftsTop20Reranked, goldSet, it.q.primaryID, 10)
	}

	for _, mode := range []string{"simple", "enhanced"} {
		m := byMode[mode]
		n := float64(m.queries)
		t.Logf("=== Deep Retrieval Benchmark [%s] (%d docs, %d queries) ===", mode, len(docs), m.queries)
		t.Logf("  Avg recalled pool size : PG=%.1f | FTS5=%.1f", m.pgAvgHits/n, m.ftsAvgHits/n)
		t.Logf("  PG vs FTS5 Pool Parity : FullExact=%d/%d (MeanJacc=%.4f) | Top10Jacc=%.4f | Top20Jacc=%.4f",
			m.fullParityExact, m.queries, m.fullJaccSum/n, m.top10JaccSum/n, m.top20JaccSum/n)
		t.Logf("  Coarse PG   (ts_rank)  : R@5=%.3f  R@10=%.3f  R@20=%.3f  R@50=%.3f | MRR@10=%.4f | NDCG@10=%.4f",
			m.pgRecall5/n, m.pgRecall10/n, m.pgRecall20/n, m.pgRecall50/n, m.pgCoarseMRR10/n, m.pgCoarseNDCG10/n)
		t.Logf("  Coarse FTS5 (bm25)     : R@5=%.3f  R@10=%.3f  R@20=%.3f  R@50=%.3f | MRR@10=%.4f | NDCG@10=%.4f",
			m.ftsRecall5/n, m.ftsRecall10/n, m.ftsRecall20/n, m.ftsRecall50/n, m.ftsCoarseMRR10/n, m.ftsCoarseNDCG10/n)
		t.Logf("  Reranked PG@20->Token  : Top1=%d/%d (%.1f%%) | MRR@10=%.4f | NDCG@10=%.4f",
			m.pgRerankTop1, m.queries, 100*float64(m.pgRerankTop1)/n, m.pgRerankMRR10/n, m.pgRerankNDCG10/n)
		t.Logf("  Reranked FTS5@20->Token: Top1=%d/%d (%.1f%%) | MRR@10=%.4f | NDCG@10=%.4f",
			m.ftsRerankTop1, m.queries, 100*float64(m.ftsRerankTop1)/n, m.ftsRerankMRR10/n, m.ftsRerankNDCG10/n)
		if len(m.divergences) > 0 {
			t.Logf("  Full-set divergences (%d queries):\n%s", len(m.divergences), strings.Join(m.divergences, "\n"))
		}
	}

	// Quality guardrails on the 1,000+ doc hard-negative benchmark:
	enh := byMode["enhanced"]
	n := float64(enh.queries)
	if enh.pgRecall20/n < 0.90 || enh.ftsRecall20/n < 0.90 {
		t.Fatalf("enhanced Recall@20 dropped below 0.90: pg=%.3f fts5=%.3f", enh.pgRecall20/n, enh.ftsRecall20/n)
	}
	if float64(enh.pgRerankTop1)/n < 0.90 || float64(enh.ftsRerankTop1)/n < 0.90 {
		t.Fatalf("enhanced Reranked Top-1 dropped below 90%%: pg=%d/%d fts5=%d/%d",
			enh.pgRerankTop1, enh.queries, enh.ftsRerankTop1, enh.queries)
	}
}

// ============================================================================
// Part 3: Explicit Engine Semantic Divergence Probes
// ============================================================================

func TestDeepEngineSemanticDivergenceProbes(t *testing.T) {
	pgRun := newPGRunner(t)
	sqRun := newSQLiteRunner(t)

	// Probe 1: Ordered PG <N> vs Unordered FTS5 NEAR on reversed tokens.
	pgProx := pg.ProximityExpr([]string{"机器", "学习"}, 2, 4)
	ftsProx := fts5.ProximityExpr([]string{"机器", "学习"}, 2)
	docForward := "机器 好的 学习"
	docReversed := "学习 好的 机器"

	pgRes, err := pgRun.exec(fmt.Sprintf(
		"SELECT (to_tsvector('simple', %s) @@ to_tsquery('simple', %s))::text || '|' || (to_tsvector('simple', %s) @@ to_tsquery('simple', %s))::text;",
		sqlQuote(docForward), sqlQuote(pgProx), sqlQuote(docReversed), sqlQuote(pgProx),
	))
	if err != nil {
		t.Fatalf("PG reversed proximity probe failed: %v", err)
	}
	ftsRes, err := sqRun.exec(fmt.Sprintf(`
CREATE VIRTUAL TABLE p_rev USING fts5(id UNINDEXED, body, tokenize='unicode61');
INSERT INTO p_rev VALUES ('fwd', %s), ('rev', %s);
SELECT group_concat(id, ',') FROM (SELECT id FROM p_rev WHERE p_rev MATCH %s ORDER BY rowid);
`, sqlQuote(docForward), sqlQuote(docReversed), sqlQuote(ftsProx)))
	if err != nil {
		t.Fatalf("FTS5 reversed proximity probe failed: %v", err)
	}
	t.Logf("Probe 1 (Proximity Order)  : PG(fwd|rev)=%s | FTS5(hits)=%s  [PG is ordered, FTS5 NEAR is unordered]",
		strings.TrimSpace(pgRes), strings.TrimSpace(ftsRes))
	if strings.TrimSpace(pgRes) != "true|false" {
		t.Fatalf("expected PG ordered proximity true|false, got %q", pgRes)
	}
	if strings.TrimSpace(ftsRes) != "fwd,rev" {
		t.Fatalf("expected FTS5 unordered NEAR fwd,rev, got %q", ftsRes)
	}

	// Probe 2: Diacritics — FTS5 default unicode61 (remove_diacritics 1) vs remove_diacritics 0 vs PG simple.
	pgDia, err := pgRun.exec(`
CREATE TEMP TABLE d_dia (id text, tsv tsvector);
INSERT INTO d_dia VALUES ('accented', to_tsvector('simple', 'résumés')), ('plain', to_tsvector('simple', 'resumes'));
SELECT coalesce(string_agg(id, ',' ORDER BY id), '') FROM d_dia WHERE tsv @@ to_tsquery('simple', '''résumés''');
`)
	if err != nil {
		t.Fatalf("PG diacritic probe failed: %v", err)
	}
	ftsDiaDefault, err := sqRun.exec(`
CREATE VIRTUAL TABLE d_def USING fts5(id UNINDEXED, body, tokenize='unicode61');
INSERT INTO d_def VALUES ('accented', 'résumés'), ('plain', 'resumes');
SELECT group_concat(id, ',') FROM (SELECT id FROM d_def WHERE d_def MATCH '"résumés"' ORDER BY id);
`)
	if err != nil {
		t.Fatalf("FTS5 default diacritic probe failed: %v", err)
	}
	ftsDiaStrict, err := sqRun.exec(`
CREATE VIRTUAL TABLE d_str USING fts5(id UNINDEXED, body, tokenize='unicode61 remove_diacritics 0');
INSERT INTO d_str VALUES ('accented', 'résumés'), ('plain', 'resumes');
SELECT group_concat(id, ',') FROM (SELECT id FROM d_str WHERE d_str MATCH '"résumés"' ORDER BY id);
`)
	if err != nil {
		t.Fatalf("FTS5 strict diacritic probe failed: %v", err)
	}
	t.Logf("Probe 2 (Diacritics)       : PG(simple)=%s | FTS5(unicode61)=%s | FTS5(remove_diacritics 0)=%s",
		strings.TrimSpace(pgDia), strings.TrimSpace(ftsDiaDefault), strings.TrimSpace(ftsDiaStrict))
	if strings.TrimSpace(pgDia) != "accented" || strings.TrimSpace(ftsDiaStrict) != "accented" {
		t.Fatalf("expected PG and FTS5(remove_diacritics 0) to match only 'accented'")
	}
	if strings.TrimSpace(ftsDiaDefault) != "accented,plain" {
		t.Fatalf("expected default FTS5 unicode61 to fold diacritics and match accented,plain, got %q", ftsDiaDefault)
	}

	// Probe 3: FineGrained > 4 subtokens — verify both PG ('a b c d e' -> <->) and FTS5 ("a" + "b" + ...) match adjacent sequence.
	plan5 := query.Plan{
		Clauses: []query.Clause{
			{
				Text: "longcompound",
				Terms: []query.WeightedTerm{
					{
						Text:            "国有资产监督管理委员会",
						Weight:          1.0,
						FineGrained:     []string{"国有", "资产", "监督", "管理", "委员", "会"},
						FineGrainedSlop: 2,
					},
				},
			},
		},
	}
	pgQ5 := pg.Translate(plan5, pg.Config{})
	ftsQ5 := fts5.Translate(plan5, fts5.Config{})
	docFG := "国有 资产 监督 管理 委员 会"
	pgFGRes, err := pgRun.exec(fmt.Sprintf(
		"SELECT (to_tsvector('simple', %s) @@ to_tsquery('simple', %s))::text;",
		sqlQuote(docFG), sqlQuote(pgQ5.TSQuery),
	))
	if err != nil {
		t.Fatalf("PG 6-subtoken FineGrained probe failed: %v", err)
	}
	ftsFGRes, err := sqRun.exec(fmt.Sprintf(`
CREATE VIRTUAL TABLE fg6 USING fts5(id UNINDEXED, body, tokenize='unicode61');
INSERT INTO fg6 VALUES ('hit', %s);
SELECT count(*) FROM fg6 WHERE fg6 MATCH %s;
`, sqlQuote(docFG), sqlQuote(ftsQ5.MatchExpr)))
	if err != nil {
		t.Fatalf("FTS5 6-subtoken FineGrained probe failed: %v", err)
	}
	t.Logf("Probe 3 (FineGrained 6-sub): PG=%s | FTS5=%s", strings.TrimSpace(pgFGRes), strings.TrimSpace(ftsFGRes))
	if strings.TrimSpace(pgFGRes) != "true" || strings.TrimSpace(ftsFGRes) != "1" {
		t.Fatalf("expected 6-subtoken FineGrained adjacent match on both engines, pg=%q fts5=%q", pgFGRes, ftsFGRes)
	}
}

// ============================================================================
// Metric & formatting helpers
// ============================================================================

func topK(ids []string, k int) []string {
	if len(ids) <= k {
		return ids
	}
	return ids[:k]
}

func recallAtK(ranked []string, gold map[string]struct{}, k int) float64 {
	if len(gold) == 0 {
		return 1.0
	}
	hits := 0
	for _, id := range topK(ranked, k) {
		if _, ok := gold[id]; ok {
			hits++
		}
	}
	return float64(hits) / float64(len(gold))
}

func mrrAtK(ranked []string, gold map[string]struct{}, k int) float64 {
	for i, id := range topK(ranked, k) {
		if _, ok := gold[id]; ok {
			return 1.0 / float64(i+1)
		}
	}
	return 0.0
}

func ndcgAtK(ranked []string, gold map[string]struct{}, primaryID string, k int) float64 {
	if len(gold) == 0 {
		return 1.0
	}
	gain := func(id string) float64 {
		if id == primaryID {
			return 2.0 // graded relevance: primary gold = 2, secondary gold = 1
		}
		if _, ok := gold[id]; ok {
			return 1.0
		}
		return 0.0
	}
	dcg := 0.0
	for i, id := range topK(ranked, k) {
		g := gain(id)
		if g > 0 {
			dcg += (math.Pow(2, g) - 1) / math.Log2(float64(i+2))
		}
	}
	// Ideal DCG
	var idealGains []float64
	for id := range gold {
		idealGains = append(idealGains, gain(id))
	}
	sort.Slice(idealGains, func(i, j int) bool { return idealGains[i] > idealGains[j] })
	idcg := 0.0
	for i, g := range idealGains {
		if i >= k {
			break
		}
		idcg += (math.Pow(2, g) - 1) / math.Log2(float64(i+2))
	}
	if idcg == 0 {
		return 0
	}
	return dcg / idcg
}

func setDiff(a, b []string) (onlyA, onlyB []string) {
	sa := toStringSet(a)
	sb := toStringSet(b)
	for _, x := range a {
		if _, ok := sb[x]; !ok {
			onlyA = append(onlyA, x)
		}
	}
	for _, x := range b {
		if _, ok := sa[x]; !ok {
			onlyB = append(onlyB, x)
		}
	}
	return onlyA, onlyB
}

func meanFloat(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	sum := 0.0
	for _, x := range xs {
		sum += x
	}
	return sum / float64(len(xs))
}

func minFloat(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	m := xs[0]
	for _, x := range xs[1:] {
		if x < m {
			m = x
		}
	}
	return m
}

func percentileFloat(xs []float64, p float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	cp := append([]float64(nil), xs...)
	sort.Float64s(cp)
	idx := int(math.Floor(p * float64(len(cp)-1)))
	if idx < 0 {
		idx = 0
	}
	if idx >= len(cp) {
		idx = len(cp) - 1
	}
	return cp[idx]
}

func truncateRunes(s string, max int) string {
	r := []rune(s)
	if len(r) <= max {
		return s
	}
	return string(r[:max]) + "..."
}

func truncateSlice(s []string, max int) []string {
	if len(s) <= max {
		return s
	}
	out := make([]string, max+1)
	copy(out, s[:max])
	out[max] = fmt.Sprintf("...(+%d)", len(s)-max)
	return out
}

// Keep unused import guard clean if filepath is referenced by build tags.
var _ = filepath.Join
