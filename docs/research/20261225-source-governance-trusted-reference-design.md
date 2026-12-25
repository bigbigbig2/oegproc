# SG-V1：源数据来源治理与可信物理参考版本设计

## 预注册（2026-12-25）

用户明确授权独立完成来源治理与可信物理参考版本设计。基线master 4b7c9bd1c424386f84e80b85e9c671cad82e253e。允许真实来源核对、原始文件完整性及分层登记、有限公开官方资源审计、独立登记册/候选参考设计验证。不修改现有Loader、datasets、生产ABI、BC、Judge、原V4/V4.1参考和考卷，**不发布、替换新的生产或训练物理参考，不实际批量翻转，不更改原拆分、不启动K2/3/4、不训练、不编码或跑产品Judge。** 新登记和design均audit-only；所有unknown不得默认为已知。需后续另批准、审核、新seal才可启用修正版参考。

## SG0｜全量本地MatSynth身份注册

- 固定五个原有matsynth_v22 TAR：四训练800材质/4000裁片、一测试89材质/445裁片，预期889、4445，每裁片6 PNG+meta（26,670 PNG）。逐TAR实际SHA/字节，流式全成员实际SHA、size、offset、路径和metadata；检查global/q0–q3每组1、已有required suffix/blacklist、crop/资产身份，报告具体缺失/重复。
- Pillow成熟库、PNG IHDR/Header记录原编码位深/模式/尺寸和颜色tag存在；只读原始字节/metadata，不能以文件名推方向。Protected test仅原容器、成员、header、SHA及旧metadata，禁止解码测试像素、调候选、作训练。按历史name-SHA排序验证720/80真实拆分和test89原有身份，不重分配；同时检查全6有序编码hash joint重复/跨组、单通道SHA重复另计，不把编码SHA不同当像素/语义必不重复；上游祖源未知不得宣布来源家族隔离。
- 889素材八种命名层 acg/cgbc/st/tc/th/js/ms/numeric 只是本地名称，metadata实际name/tag；provider/许可/revision/原始变换链未知，逐项登记证据，禁止猜numeric/MS归属。K0六对应源方向证据挂相应global，不传播其它四crop或整provider。

## SG1｜有限新独立对应来源核验

来源权威：MatSynth官方作者发布gvecchio/MatSynth、原CVPR2024论文和官方download脚本；声明采用OpenGL Y向上及发布normal.png，不等于本地二次包装normal_dx内容。优先官方确定revision同名行normal/basecolor/metadata/source/link/license；仅允许有界API/metadata及可验证HTTP Range Parquet少量列/行，不下载整GB shard，不无界扫描。不支持viewer/无法定位或同版对应则实际标未测；合法必要时仅在隔离vendor中引入成熟PyArrow等并锁定版本/许可，不改现venv。若工具/网络成本超预算停止该子机制，不为跑通整库下载。

固定12槽覆盖8命名层与4tar，排除历史80dev、K0已核对6个来源及固定V4/V4.1已观测source。每槽候选只按 SHA256('SOURCE-GOV-V1|'+name)排序取前三，先冻结全部候选。tar0 acg/cgbc/ms；tar1 st/tc/numeric；tar2 acg/st/th；tar3 cgbc/tc/js。按源同名同版/作者身份许可/可取得性取第一可得来源；取得后不依方向/相关性替换，低相关、歧义、无法确认版本也作为测量结果留存，不无限追加。禁止test像素抽测。

来源优先官方MatSynth同名发布行及明确metadata作者源，其次可验证公开原provider同名资源。官方双GL/DX图最高方向对照；单normal须确切官方声明该图方向，缺声明只报对齐诊断不判方向，derived反转不是官方第二份。使用成熟OpenCV/Pillow和原K0/SGF固定native16-bit/AREA→512/round8。Color三个存在足够变化的通道相关≥.8、Normal X相关>.8用于身份控制，两官方配对R/B相同G互补≤1 U16；两个Y相关异号、偏好相关绝对值≥.8且RMSE比≥2才判该global方向。若单官方方向声明明确，与固定声明图或其derived反转同样控制、另标级别；官方不同版/颜色或X不明/低变化/身份不确定一律不传播。禁止裁片旋转/平移/翻转搜索或最优配准。所有源固定变换和真实byte/metadata/许可/拒绝保留。不会用相关或Judge选源修正。

新增公开资源及便携依赖总350MB、每候选素材40MB、15min网络限时、CPU。优先现成合法接口；运输/工具问题可安全修正，不以结果重选或无限搜索。各URL/最终URL/版本/SHA/证据及缺测留存。

## SG2｜真实六景原作者语义和历史参考边界

只读真实GLTF/GLB JSON/源图片/绑定、独立属性网格和单独来源，现H5/SGF源实包与K1实际projection证据；核对Bistro普通PNG fallback实际存在/缺失、DDS扩展来源实际selected、真实有损及作者Mip；不下载补齐或修改。建立独立Source Semantic IR：原作者workflow/因子/颜色空间与分量/UV transform和sampler/alphaMode cutoff/emissive/normalScale/扩展及几何切架，原字段不可因canonical MR投影而丢失。

实际筛选 direct MR、原生共同采样和尺寸、OPAQUE、无材质扩展及发光的core9候选，再按PNG/JPEG/DDS、实际共享source SHA连通组区别，声明core9候选不等于原作者法线/BRDF证实。非MR或其它扩展/投影只作为源运输/其自身workflow，独立保留。所有已用于K1/旧评测资产不成为新blind。为5个本地Khronos模型获取≤10MB官方元数据/README/metadata/REUSE许可，固定glTF-Sample-Assets revision及必要固定附加归档glTF-Sample-Models版本（不搜索历史强行匹配），官方contents blob SHA/size或LFS OID与本机同名实际文件身份比较；不下载整模型，不依据第三方镜像license，问题/商标标签/用途限制保留；包括AntiqueCamera。未知仍unknown。保留旧V4/V4.1完整seal、16窗口历史9blind+7regression、原geometry、A/B门及指纹。不启动新图像重绘、Judge或BC。

## SG3｜可信物理参考版本候选设计及登记验证

实际生成audit-only来源登记、issue/evidence和候选设计，使用现有v4.1 seal、成熟作者代码/官方Khronos glTF/PNG/MikkTSpace；不发布新生产或训练reference。

五层身份：
1. R0 原作者编码容器/成员、来源/授权/精确revision/raw SHA；
2. A 固定语义适配（decode/swizzle、transfer、Normal符号与坐标、XYZ/scale、原生网格采样、源决策证据，顺序及前后SHA、代码/环境/参数/误差）；
3. P 独立物理参考（原生精度U16/F32、真实语义/单位、独立网格、几何/TBN及作者属性范围；不凭Judge优劣定义真值）；
4. C 当前ABI九U8及规范/批准P1（投影误差、未覆盖字段、近似责任，P1≤5清零不回写P）；
5. J 固定Judge、补充、BC、fixture和适用coverage。永远区分source、adapter、reference、canonical projection、fixture、split、Judge/diagnostics/BC SHA；禁止mutable latest或Judge选源。旧原始 reference与证据不覆盖。

设计并落地audit-only登记schema、source/crop/member/issue/evidence/ref候选与split清单、hash封印。在隔离环境优先使用成熟JSON Schema库进行schema校验及缺字段/篡改负控（若无法安装说明，仍执行专用引用和哈希校验，非generic schema替代）；不改原venv。证据独立T0未知/T1本地exact/T2官方身份及revision确认；S0未知/S1声明/S2独立明确方向/S3几何及物理/光学证据；representability完整/部分/unknown、不支持及license状态各自独立，不是模糊总分。局部强匹配不升级整个来源族，所有新P/训练/产品eligible默认false。现旧V4/V4.1 seal原样。

原720/80/89及历史已观测16窗身份保持，已观测样本绝非新blind。未来prospective_holdout必须从独立作者/祖源组、版本/crop/真实共享源和场景组隔离，开发前预注册，冻结后独立评价。此轮不创建新blind。原始编码hash不等不能证明无来源重叠。全量source identity和问题治理完成后，正式修正版参考需要后一轮明确授权、来源决定及适配器独立真值/不变性（颜色/Normal/TBN/原生网格、Alpha、原始属性/误差）、原合同不变检查和新seal，之后才独立Judge；本轮只设计和登记。

## 输出、预算及保护

唯一研究记录，隔离新目录 artifacts/tmp_probes/source_governance_20261225/{inventory,official,scene,registry}、artifacts/gate_reports/source_governance_20261225 对应目录；严禁改旧源码/数据/参考/生产合同。来源/许可证和文件SHA可复核，缺失明确列原机器v22打包脚本、日志、上游精确snapshot、全原生作者资源等所需，不能臆造。预估本地流式哈希1–3min、网络≤15min、登记/场景/设计5–10min并行、总新增证据≤450MB。协议锁定后实际执行有限审计并停止，用户另批准才进入新物理参考发布与K2等。

## 已有证据与依赖指纹

- src/oegproc/data/matsynth_loader.py — SHA-256 b16d0f6ebaf7d667f6b56d00b68d7554b4de43e21d46cd1359c70bc1af6b3e65
- src/oegproc/data/blacklist.py — SHA-256 3eeb8af7f0c7a8e37f9e665508177772b2b5e698a4cc1ad57135c299fd9f5589
- src/oegproc/gltf_io.py — SHA-256 a45e17c07e5cf32aa48b56866609741fd62ec9df74125f06d2401dc036e6d19d
- src/oegproc/legacy_ddna.py — SHA-256 426dd17bc0a943a85440574153bd09b6a50d5d921d10ecb9389893b94debf252
- src/oegproc/judge/judge_v3.py — SHA-256 2d759fd55ead6bdb50af867b1ce1b1906a044b202320ce0b84ffe7d78df40cb3
- src/oegproc/judge/diagnostics.py — SHA-256 7e5676ac26bf6f5af34b2a2bee6c6de56e196939262de9d9a19e6e9900e15be8
- runtime_wgsl/bc7_bc5_multimode_tail.wgsl — SHA-256 557eaab53ed5fc0c1f5176a90bb02e74d907d3cfdef68a3c40e7a19484fd93ae
- benchmarks/v4_inputs.json — SHA-256 b4438d8c5eed2fcf1e7eb2fdb22543b817e7d0af1dcf300b33b667fc38759bfa
- benchmarks/v4_sources.json — SHA-256 04bf50cf5e4049286a99872d49df1eeed1728fa3f33fff4a7e4db99dc88a669b
- benchmarks/v41_physical_source_v1/seal.json — SHA-256 9a71398124e96fef887aeac2451ef2dfa76b4fe77364dce6e2a218ea1a5c9827
- benchmarks/v41_physical_source_v1/v41_sources.json — SHA-256 406e67e1b50ddf89ed6cb33e6ad8f4e61ea492e7ce3f42f92582c2ee4e2b5b31
- artifacts/gate_reports/k0_k1_20261225/final_decision.json — SHA-256 860e4453e62005f877648be443b71fe91df937e0c53205282ff609fd5c149f30
- artifacts/gate_reports/k0_k1_20261225/k0/normal_source_results.json — SHA-256 f31aea82038950675b6386349ed3c9fcbb3a4a7e78ec79b15d173f4efc6309ad
- artifacts/gate_reports/k0_k1_20261225/k0/scene_contract/normal_independent_recheck.json — SHA-256 f1b0f6f5ec8bbdbefbf53cde805a601d859bc0081dfec4bbc33845c24c8e0934
- artifacts/gate_reports/k0_k1_20261225/k0/scene_contract/scene_semantic_coverage.json — SHA-256 6aa4aae6f12bb4595a163ccb01fb738cb47edc7072ca5ea726f9037e4facbafb
- artifacts/gate_reports/k0_k1_20261225/k1_scene/source_semantics.json — SHA-256 6bbd2b705f1d33f854d7e5597f7ee09752c727b7450d1c4582ad39501ee7fe18
- artifacts/gate_reports/k0_k1_20261225/k1_scene/scene_capacity_audit.json — SHA-256 32115181f122c1e5ce69f3d418dc48d0ceb3cbf5e5999ef45a3c9015a598401b
- artifacts/tmp_probes/adaptive_phase1_20261225/rd/source_audit.json — SHA-256 2b8f6725dee2de03ab6cd6add41891cfeaaf2305449e618e1999c776aecf5988
- artifacts/tmp_probes/adaptive_phase3_20261225/sgf_author_height/audit_alignment.py — SHA-256 212a93ce6c0e51da54cc6a9cf3548f688c6477d15652dc2c40804852a3c74968
- artifacts/tmp_probes/adaptive_phase3_20261225/sgf_author_height/audit_handedness.py — SHA-256 01ceef9b309f6ab8d219e617133057c99fc9e0f1cd8613736580c6f83d3ef6b1
- artifacts/gate_reports/adaptive_phase2_20261225/scene_census/canonical_physical_census.json — SHA-256 51c950c922ae714c7c8fb998b4a41b5e426e618e1c86a08bc0f98d6412211c88
- artifacts/gate_reports/adaptive_phase2_20261225/h5_native_pack/h5_scene_plan.json — SHA-256 b43c26ec16a88f45a46633758fa1c17056c499d39429b498e452da19ca5c2c10
- artifacts/gate_reports/adaptive_phase2_20261225/h5_native_pack/h5_independent_audit.json — SHA-256 24ca27971d4266e7117101d06a564c03f032b77c405b91ef97aa82711e760331
