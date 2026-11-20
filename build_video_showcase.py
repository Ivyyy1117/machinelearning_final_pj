"""Build a standalone, video-heavy HTML slide deck for the Push-T experiments."""

import base64
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
STYLE_SOURCE = ROOT / "PJ7_PROGRESS_PRESENTATION.template.html"
OUTPUT = ROOT / "PJ7_VIDEO_SHOWCASE.html"

VIDEOS = {
    "EXPERT_PUSH_A": "outputs/push_t/expert-train-demo_100.mp4",
    "EXPERT_PUSH_B": "outputs/push_t/expert-train-demo_101.mp4",
    "EXPERT_SHAPE_A": "outputs/shape_mix/expert-train-demo_100.mp4",
    "EXPERT_SHAPE_B": "outputs/shape_mix/expert-train-demo_101.mp4",
    "EXPERT_RANDOM_A": "outputs/push_t_random/expert-train-demo_300.mp4",
    "EXPERT_RANDOM_B": "outputs/push_t_random/expert-train-demo_301.mp4",
    "BASE_SUCCESS_A": "outputs/act-push-t-50/eval-final-rerun/episode-000.mp4",
    "BASE_SUCCESS_B": "outputs/act-push-t-50/eval-final-rerun/episode-002.mp4",
    "BASE_SUCCESS_C": "outputs/act-push-t-50/eval-final-rerun/episode-003.mp4",
    "SHAPE_T": "outputs/act-shape-mix-90/eval-final/episode-000.mp4",
    "SHAPE_L": "outputs/act-shape-mix-90/eval-final/episode-004.mp4",
    "SHAPE_I": "outputs/act-shape-mix-90/eval-final/episode-008.mp4",
    "RANDOM_SUCCESS_A": "outputs/act-push-t-random-120/eval/episode-009.mp4",
    "RANDOM_SUCCESS_B": "outputs/act-push-t-random-120/eval/episode-022.mp4",
    "RANDOM_UNSTABLE": "outputs/act-push-t-random-120/eval/episode-017.mp4",
    "RANDOM_CLOSE": "outputs/act-push-t-random-120/eval/episode-004.mp4",
    "RANDOM_FAIL": "outputs/act-push-t-random-120/eval/episode-000.mp4",
}


def video(token, title, note, tone="cyan"):
    return f'''<div class="video-card"><video controls muted loop playsinline preload="metadata" src="data:video/webm;base64,__{token}__"></video><div class="caption"><b>{title}</b><span class="{tone}">{note}</span></div></div>'''


def slide(title, kicker, content, number):
    return f'''<section class="slide" data-title="{title}"><span class="section-no">{number:02d}</span><div class="kicker">{kicker}</div>{content}</section>'''


def build_body():
    slides = []
    slides.append('''<section class="slide active" data-title="封面"><div class="kicker">PJ7 · Embodied AI · Video Showcase</div><h1>Panda Push‑T<br><span class="cyan">实验影像与模型架构</span></h1><p class="lead">17 段内嵌视频：从脚本专家生成数据，到 ACT 闭环策略，再到典型成功与失败</p><div class="row" style="margin-top:18px"><span class="pill"><i class="dot"></i>双相机视觉</span><span class="pill"><i class="dot" style="background:var(--amber)"></i>ACT · 21.87M</span><span class="pill"><i class="dot" style="background:var(--green)"></i>完全离线播放</span></div><div class="hero-mark"><div class="tee"></div></div><div class="footer-note">组内实验演示 · 2026.11.11</div></section>''')
    slides.append(slide("内容地图", "Showcase map", '''<h2>这份演示稿只讲我们实际跑过的 Push‑T 系列</h2><div class="grid4"><div class="card accent"><div class="number cyan">6</div><p>脚本专家示范</p></div><div class="card"><div class="number">6</div><p>基础 / ShapeMix 成功</p></div><div class="card warn"><div class="number amber">2</div><p>随机版成功</p></div><div class="card danger"><div class="number red">3</div><p>随机版困难案例</p></div></div><div class="timeline"><div class="stage done"><b>数据</b><br><small>物理仿真专家</small></div><div class="stage done"><b>模型</b><br><small>ACT + ResNet‑18</small></div><div class="stage done"><b>训练</b><br><small>15k / 20k</small></div><div class="stage done"><b>评估</b><br><small>闭环 rollout</small></div></div><div class="callout"><p>本稿不包含 Lift；聚焦基础 Push‑T、T/L/I 多形状与全角度随机化三条已完成路线。</p></div>''', 1))
    slides.append(slide("系统是什么", "System stack", '''<h2>Panda 是执行者；MuJoCo 与 robosuite 是世界</h2><div class="flow" style="margin-top:20px"><div class="node"><div class="number cyan">ACT</div><b>视觉策略</b><p class="mini muted">从图像预测动作块</p></div><span class="arrow">→</span><div class="node"><div class="number">Panda</div><b>7 轴机械臂</b><p class="mini muted">末端位姿 + 两指夹爪</p></div><span class="arrow">→</span><div class="node"><div class="number">robosuite</div><b>任务框架</b><p class="mini muted">相机、控制器、重置</p></div><span class="arrow">→</span><div class="node"><div class="number green">MuJoCo</div><b>物理引擎</b><p class="mini muted">碰撞、摩擦、动力学</p></div></div><div class="grid3"><div class="card flat"><b>输入</b><p class="muted">固定相机 + 腕部相机 + 9-D机器人状态</p></div><div class="card flat"><b>输出</b><p class="muted">7-D OSC_POSE 增量动作</p></div><div class="card flat"><b>频率</b><p class="muted">20 Hz；每步重新观察并闭环执行</p></div></div>''', 2))
    slides.append(slide("基础专家示范", "Expert demonstrations · baseline", f'''<h2>基础 Push‑T：脚本专家如何制造训练数据</h2><div class="grid2 video-grid">{video("EXPERT_PUSH_A","专家示范 A","train seed 100")}{video("EXPERT_PUSH_B","专家示范 B","train seed 101")}</div><div class="callout"><p>专家能访问仿真中的物体与目标真值；ACT 训练时不能，它只能看 RGB 和机器人自身状态。</p></div>''', 3))
    slides.append(slide("多形状专家示范", "Expert demonstrations · ShapeMix", f'''<h2>ShapeMix：同一采集器覆盖 T / L / I</h2><div class="grid2 video-grid">{video("EXPERT_SHAPE_A","多形状示范 A","T/L/I 随机")}{video("EXPERT_SHAPE_B","多形状示范 B","独立随机初态")}</div><p class="muted">每次 hard reset 随机选择几何；移动物体与绿色目标始终使用同一形状。</p>''', 4))
    slides.append(slide("随机化专家示范", "Expert demonstrations · randomized", f'''<h2>全角度 + 大范围位置 + 8 个实体干扰物</h2><div class="grid2 video-grid">{video("EXPERT_RANDOM_A","随机版专家 A","360° + clutter","amber")}{video("EXPERT_RANDOM_B","随机版专家 B","另一随机布局","amber")}</div><div class="grid3"><div class="card flat"><b>目标角度</b><div class="number">360°</div></div><div class="card flat"><b>干扰物</b><div class="number">8</div></div><div class="card flat"><b>有效轨迹</b><div class="number">144</div></div></div>''', 5))
    slides.append(slide("数据如何生成", "Data pipeline", '''<h2>从随机场景到 HDF5 时序数据</h2><div class="flow"><div class="node"><b>① Reset</b><p class="mini muted">采样初态与目标</p></div><span class="arrow">→</span><div class="node"><b>② Expert</b><p class="mini muted">接近 / 下降 / 推动</p></div><span class="arrow">→</span><div class="node"><b>③ Physics</b><p class="mini muted">真实接触动力学</p></div><span class="arrow">→</span><div class="node"><b>④ Gate</b><p class="mini muted">连续成功 20 步</p></div><span class="arrow">→</span><div class="node"><b>⑤ HDF5</b><p class="mini muted">压缩、分 train/valid</p></div></div><div class="row"><div class="col card"><h3>每帧</h3><div class="grid2" style="margin-top:12px"><div class="chip">images：2×96×96×3</div><div class="chip">state：9-D</div><div class="chip">actions：7-D</div><div class="chip">simulator_state</div></div></div><div class="col card"><h3>数据规模</h3><table class="compare"><tr><td>基础</td><td>50 train</td><td>10 valid</td></tr><tr><td>ShapeMix</td><td>90 train</td><td>18 valid</td></tr><tr><td>随机化</td><td>120 train</td><td>24 valid</td></tr></table></div></div>''', 6))
    slides.append(slide("ACT 输入输出", "Policy interface", '''<h2>策略看两路图像，一次预测未来 20 个动作</h2><div class="schema" style="flex:1"><div class="stack"><div class="label">Observation</div><div class="chip">Agentview RGB</div><div class="chip">Eye-in-hand RGB</div><div class="chip">EEF position · 3</div><div class="chip">EEF quaternion · 4</div><div class="chip">Gripper joints · 2</div></div><div class="brain"><strong>ACT</strong><div class="number cyan">20×7</div><p class="mini muted">future action chunk</p></div><div class="stack"><div class="label">Action</div><div class="chip">Δ position · 3</div><div class="chip">Δ rotation · 3</div><div class="chip">gripper · 1</div><div class="chip" style="border-color:#42d7d077">执行 1 步 → 重新观察</div></div></div><div class="callout"><p>闭环意味着每个动作后都重新看环境；后续预测会根据物体真实移动及时修正。</p></div>''', 7))
    slides.append(slide("ACT 模型架构", "Model architecture", '''<h2>ResNet‑18 负责看，Transformer 负责规划动作块</h2><div class="arch" style="flex:1"><div class="tower"><div class="label">Visual encoder ×2</div><div class="block">RGB image</div><div class="block hot">ImageNet ResNet‑18</div><div class="block">spatial tokens + sine PE</div></div><div class="tower"><div class="label">Condition & latent</div><div class="block">9-D robot state</div><div class="block latent">CVAE latent z</div><div class="block">camera / position tokens</div></div><div class="tower"><div class="label">Transformer</div><div class="block hot">4 encoder + 4 decoder</div><div class="block">hidden 256 · 8 heads</div><div class="block">20 future × 7-D</div></div></div><div class="grid4"><div class="card flat"><b>21.87M</b><p class="mini muted">参数</p></div><div class="card flat"><b>L1 + 10·KL</b><p class="mini muted">损失</p></div><div class="card flat"><b>AdamW</b><p class="mini muted">优化器</p></div><div class="card flat"><b>BF16</b><p class="mini muted">训练精度</p></div></div>''', 8))
    slides.append(slide("训练与评估", "Training & evaluation", '''<h2>离线模仿训练，在线闭环验收</h2><div class="timeline"><div class="stage done"><b>归一化</b><br><small>只用训练集 μ/σ</small></div><div class="stage done"><b>随机采样</b><br><small>时间点 + 未来20步</small></div><div class="stage done"><b>优化</b><br><small>batch 32</small></div><div class="stage done"><b>验证</b><br><small>每500步</small></div><div class="stage done"><b>Best checkpoint</b><br><small>按 validation loss</small></div><div class="stage done"><b>30 rollouts</b><br><small>未见随机初态</small></div></div><div class="grid4"><div class="card"><div class="label">IoU</div><div class="number cyan">≥.85</div></div><div class="card"><div class="label">连续保持</div><div class="number">20</div></div><div class="card"><div class="label">基础训练</div><div class="number">15k</div></div><div class="card"><div class="label">随机版训练</div><div class="number amber">20k</div></div></div><p class="muted">成功还要求物体直立且留在桌面；“曾经达到阈值”不等于正式持续成功。</p>''', 9))
    slides.append(slide("基础策略视频", "ACT rollouts · baseline", f'''<h2>基础 Push‑T：三个独立闭环成功回合</h2><div class="grid3 video-grid">{video("BASE_SUCCESS_A","Episode 000","IoU .881")}{video("BASE_SUCCESS_B","Episode 002","IoU .917")}{video("BASE_SUCCESS_C","Episode 003","IoU .863")}</div><div class="callout"><p><b>正式结果：</b>14 / 30 持续成功，成功率 46.7%，平均最终 IoU 0.819。</p></div>''', 10))
    slides.append(slide("ShapeMix 策略视频", "ACT rollouts · three shapes", f'''<h2>一个模型，分别推动 T、L、I</h2><div class="grid3 video-grid">{video("SHAPE_T","T 形成功","Episode 000","cyan")}{video("SHAPE_L","L 形成功","Episode 004","green")}{video("SHAPE_I","I 形成功","Episode 008","amber")}</div><div class="callout"><p><b>正式结果：</b>12 / 30 持续成功，T/L/I 各成功 4 次；说明策略确实学到跨几何视觉控制。</p></div>''', 11))
    slides.append(slide("随机版成功视频", "ACT rollouts · randomized successes", f'''<h2>最难版本仍能完成部分全角度场景</h2><div class="grid2 video-grid">{video("RANDOM_SUCCESS_A","持续成功 A","Episode 009 · IoU .857","amber")}{video("RANDOM_SUCCESS_B","持续成功 B","Episode 022 · IoU .918","green")}</div><p class="muted">两例均在从未见过的 seed 上运行；第二例最大 IoU 达到 0.945。</p>''', 12))
    slides.append(slide("随机版困难案例", "Failure gallery", f'''<h2>失败不是一种：稳定性、精度与动作方向都可能出错</h2><div class="grid3 video-grid">{video("RANDOM_UNSTABLE","瞬时成功但失稳","max .861 → final .799","red")}{video("RANDOM_CLOSE","接近阈值","max .830","amber")}{video("RANDOM_FAIL","几乎没有推进","max .020","red")}</div><div class="callout"><p>这三类案例指向不同改进：稳定保持需要闭环修正；接近阈值需要精细末端控制；不推进则反映分布覆盖不足。</p></div>''', 13))
    slides.append(slide("结果与解释", "Results & diagnosis", '''<h2>视频背后的数字</h2><div class="row"><div class="col card"><div class="barrow"><b>基础 Push‑T</b><div class="bar"><i style="width:46.7%"></i></div><strong>46.7%</strong></div><div class="barrow"><b>ShapeMix</b><div class="bar amber"><i style="width:40%"></i></div><strong>40.0%</strong></div><div class="barrow"><b>随机化挑战</b><div class="bar red"><i style="width:6.7%"></i></div><strong>6.7%</strong></div></div><div class="col stack"><div class="card"><h3>同一模型，不同任务分布</h3><p class="muted">三个任务都是 ACT + ResNet‑18；随机版并没有使用更高级模型。</p></div><div class="card warn"><h3>数据增加慢于空间扩张</h3><p class="muted">50→120 条，但角度从 ±17° 扩到 360°，并增加二维位置与8个实体。</p></div><div class="card danger"><h3>成功轨迹选择偏差</h3><p class="muted">随机专家234次尝试中90次失败；训练只看到较容易的成功子分布。</p></div></div></div>''', 14))
    slides.append(slide("结论", "Takeaways", '''<h2>目前最适合向合作者传达的三句话</h2><div class="grid3" style="flex:1"><div class="card accent"><div class="number cyan">01</div><h3>闭环主线已经跑通</h3><p class="muted">从物理仿真生成数据，到ACT训练，再到固定协议评估，链路完整可复现。</p></div><div class="card"><div class="number">02</div><h3>多形状扩展有效</h3><p class="muted">同一策略能识别并推动T/L/I，40%成功率是有意义的进阶结果。</p></div><div class="card warn"><div class="number amber">03</div><h3>下一步要拆分难度</h3><p class="muted">先做随机位置+360°无杂物，再逐步加入clutter，并从基础权重微调。</p></div></div><h1 style="margin-top:auto;font-size:clamp(46px,6vw,92px)">看视频，也看<span class="cyan">严格指标</span>.</h1>''', 15))
    return "\n".join(slides)


def main():
    source = STYLE_SOURCE.read_text(encoding="utf-8")
    style = source.split("<style>", 1)[1].split("</style>", 1)[0]
    style += "\n.video-grid{flex:1;align-items:start}.video-grid .video-card{height:100%}.video-grid video{max-height:58vh}"
    body = build_body()
    script = '''<script>(function(){var s=[].slice.call(document.querySelectorAll('.slide')),i=0,c=document.getElementById('counter'),t=document.getElementById('navTitle'),p=document.getElementById('progress');function show(n){n=Math.max(0,Math.min(s.length-1,n));s.forEach(function(x,j){x.classList.toggle('active',j===n);x.classList.toggle('exit',j<n);if(j!==n)x.querySelectorAll('video').forEach(function(v){v.pause()})});i=n;c.textContent=String(n+1).padStart(2,'0')+' / '+String(s.length).padStart(2,'0');t.textContent=s[n].dataset.title;p.style.width=((n+1)/s.length*100)+'%';location.hash='slide-'+(n+1)}document.getElementById('prev').onclick=function(){show(i-1)};document.getElementById('next').onclick=function(){show(i+1)};document.addEventListener('keydown',function(e){if(['ArrowRight','ArrowDown',' ','PageDown'].includes(e.key)){e.preventDefault();show(i+1)}else if(['ArrowLeft','ArrowUp','PageUp'].includes(e.key)){e.preventDefault();show(i-1)}else if(e.key==='Home')show(0);else if(e.key==='End')show(s.length-1);else if(e.key.toLowerCase()==='f'&&document.documentElement.requestFullscreen)document.documentElement.requestFullscreen();else if(e.key.toLowerCase()==='p')window.print()});var r=parseInt((location.hash.match(/slide-(\\d+)/)||[])[1],10);show(r?r-1:0)})();</script>'''
    document = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1"><title>PJ7 · Push-T 实验影像与模型架构</title><style>{style}</style></head><body><main class="deck">{body}</main><div class="progress" id="progress"></div><nav class="nav"><button id="prev">←</button><span class="counter" id="counter"></span><button id="next">→</button><span class="nav-title" id="navTitle"></span><span class="hint">方向键翻页 · F 全屏 · P 打印/PDF</span></nav>{script}</body></html>'''
    with tempfile.TemporaryDirectory(prefix="pj7-showcase-") as directory:
        temporary = Path(directory)
        for index, (token, relative) in enumerate(VIDEOS.items()):
            source_video = ROOT / relative
            if not source_video.is_file():
                raise FileNotFoundError(source_video)
            webm = temporary / f"video-{index}.webm"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(source_video), "-an", "-c:v", "libvpx-vp9", "-crf", "40", "-b:v", "0", "-deadline", "good", "-cpu-used", "4", str(webm)], check=True)
            document = document.replace(f"__{token}__", base64.b64encode(webm.read_bytes()).decode("ascii"))
    if "__" in document:
        unresolved = sorted({part.split("__", 1)[0] for part in document.split("__")[1::2]})
        raise RuntimeError(f"Unresolved placeholders: {unresolved}")
    OUTPUT.write_text(document, encoding="utf-8")
    print(f"Built {OUTPUT} with {len(VIDEOS)} embedded videos ({OUTPUT.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
