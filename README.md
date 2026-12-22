# 从多臂老虎机到 RLHF

一套用 three.js 做的强化学习交互课。从 5 台老虎机出发，每一层只多一两个零件：先一步决策，再一串决策；先学每个动作值多少，再直接学选每个动作的概率，最后用到大语言模型上。每一页都能单步、连续跑、调参数，公式、代码和 3D 画面同时变化。

在线看：https://wuliubao.github.io/bandit-to-rlhf/

## 目录

| 层 | 页面 | 这一层加了什么 |
| --- | --- | --- |
| 第0层 | [多臂老虎机](https://wuliubao.github.io/bandit-to-rlhf/layer0-bandit.html) | 5 座岛、5 台机器：奖励、估计 Q、误差 δ 和增量更新 Q ← Q + α(r − Q)、ε-贪心、后悔值 |
| 第1层 | [更聪明的探索](https://wuliubao.github.io/bandit-to-rlhf/layer1-explore.html) | UCB 给拉得少的加分；汤普森采样给每台一条信念曲线，各抽一个数取最大；三种方法用同一串随机数比后悔值 |
| 第2层 | [一串决策：MDP 和回报](https://wuliubao.github.io/bandit-to-rlhf/layer2-mdp.html) | 一条石板走廊：状态、动作、转移概率；奖励按 γ 打折加成回报 G；地面打滑后每局回报不同，取平均是价值 V(s) |
| 第3层 | [知道规则就能算：动态规划](https://wuliubao.github.io/bandit-to-rlhf/layer3-dp.html) | 课程第 01 讲的 3 × 4 网格：逐格套贝尔曼方程，策略评估、策略改进、策略迭代、价值迭代 |
| 第4层 | [不知道规则就去试：蒙特卡洛和 TD](https://wuliubao.github.io/bandit-to-rlhf/layer4-mc-td.html) | 还是那张网格，不知道 P：蒙特卡洛走完倒着算回报再更新，TD 走一步就用 r + γV(s′) 更新；同一批经历比误差，讲偏差和方差 |
| 第5层 | [边走边学怎么走：Q-learning 和 SARSA](https://wuliubao.github.io/bandit-to-rlhf/layer5-q-sarsa.html) | 悬崖边的石板路，每格四根 Q 小柱，ε-贪心边走边试；Q-learning 的目标取下一格最大的 Q，SARSA 用下一步真正要做的动作，学出贴着悬崖和绕开悬崖两条路，讲同策略和离策略 |
| 第6层 | [表存不下：线性近似](https://wuliubao.github.io/bandit-to-rlhf/layer6-linear.html) | 还是悬崖石板路，地面变滑，位置是两个实数；32 个特征 φ(s) 记下离每块石板中心多近，Q(s, ·) = Wφ(s)，更新只改一行 W[a] += αδφ(s)；比按石板查表学得快、掉得少，讲泛化、把石板切细再查表行不行、特征宽度 σ |
| 第7层 | [DQN：让网络自己学特征](https://wuliubao.github.io/bandit-to-rlhf/layer7-dqn.html) | 还是滑的悬崖石板路，Q 换成一张小网络（两个数进、32 个 ReLU、四个 Q 出），反向传播一步改两层；经验回放从池里随机抽 32 条一起学，目标网络每 200 步照抄一次；石板上画出 32 个隐藏单元的分界线，拿掉目标网络 Q 值会炸到几百万；max 为什么会高估，最后把查表、线性、网络三层放在一张表里比 |
| 第8层 | [直接学概率：REINFORCE](https://wuliubao.github.io/bandit-to-rlhf/layer8-reinforce.html) | 不学 Q，直接学每个方向选多大概率。先看一条小走廊，最好的走法是 59% 往右，取最大取不出来；再回到滑的悬崖石板路，同样的 32 个特征过 softmax 变成概率，走完一整局倒着算回报 G，∇log π · G 推一把，就是按回报加权的交叉熵；和 Q-learning、DQN 比，看一局估出来的坡度有多抖 |
| 第9层 | [请一个打分的：Actor-Critic](https://wuliubao.github.io/bandit-to-rlhf/layer9-actor-critic.html) | 第8层的 W 当 Actor 管怎么走，多一行 32 个数当 Critic 估 V(s)；基线跟着位置走，TD 误差 r + V(s′) − V(s) 就是优势，同一个优势教两个人，每 32 步学一次，不用等一局走完；拖动 GAE 的 λ 看功过往前摊多远，再看偏差和方差 |
| 第10层 | [每次只许改这么多：重要性采样和 TRPO](https://wuliubao.github.io/bandit-to-rlhf/layer10-trpo.html) | 旧数据乘上概率比 π新 / π旧，走法变了也还能用，同一批 128 步就能反复学；先在小走廊上看离远了会估错，再在石板路上看反复学会学过头：按旧数据算一路涨，真的回报先升后降。用 KL 量新旧走法差多远，自然梯度挑最划算的方向，步长和回退保证每次不超过 δ |
| 第11层 | [改够了就停：PPO](https://wuliubao.github.io/bandit-to-rlhf/layer11-ppo.html) | 概率比改到 1 ± ε 就不再给好处，梯度变成 0：3D 裁剪曲面上看 128 步各自走到边上停住，再看同一批学 40 遍还会不会学过头；石板路上和 TRPO、和不裁剪比；然后换成小车立杆，Actor 和 Critic 换成两张 32 个 ReLU 的小网络，还是那一行裁剪 |
| 第12层 | [照着人的喜好改：RLHF](https://wuliubao.github.io/bandit-to-rlhf/layer12-rlhf.html) | 一个 3 万参数、读过全唐诗的小 Transformer，给上句写下句。三段都在浏览器里跑：跟着人写的学（有监督微调），两句比一比学出奖励模型（可以自己当标注员，也可以自己写一句去骗它），再用第11层的 PPO 一个字一步地改，每个字扣一点 KL；把 KL 去掉，奖励模型给的分更高，写出来的全是“月月月月看” |
| 第13层 | [各省一样：DPO 和 GRPO](https://wuliubao.github.io/bandit-to-rlhf/layer13-dpo-grpo.html) | 还是第12层的小模型和考题。DPO 不学奖励模型，策略比原来更想写哪一句，就当它给的分高，拿标注对直接改；学过头两句的概率一起往下掉。GRPO 不要 Critic，同一个上句写八句，减组平均、除以组标准差当优势，和 PPO 打平。奖励能用规矩算时，奖励模型也不要了。最后五个模型一起接你出的上句 |
| 汇总层 | [算法地图](https://wuliubao.github.io/bandit-to-rlhf/summary.html) | 十四层画成一张能走的地图，每座岛摆着那一层的小模型：修了上一步的什么毛病、还剩什么、实测的数；四条线索看同一个念头怎么一路变样；七种学法在同一条滑的悬崖石板路上各走 3 万步一起比；最后一路回答问题，挑一种学法。附速查表 |
| 支线 | [MCTS](https://wuliubao.github.io/bandit-to-rlhf/branch-mcts.html) | 接在第3层后面。知道规则、局面却多得算不完，就从眼前往前搜。井字棋的一个局面：乱走的胜率会挑错，试得越多越错；把试过的走法记成一棵树，选择、扩展、模拟、回溯一次看一个动作，看树往有希望的一边长歪，和标准答案对照。最后和它下一盘四子棋 |
| 支线 | [连续动作：DDPG](https://wuliubao.github.io/bandit-to-rlhf/branch-ddpg.html) | 接在第9层后面。两关节机械臂够目标，每个关节使多大劲是 −1 到 1 的数，挑不出最大的。Critic 猜的分画成一座山，Actor 是山上的绿球，沿着 ∂Q/∂a 往上挪；影子网络每次只跟 1%，拿掉它，猜的分会飞到几十万。和切成格子的 DQN、PPO、TD3 比，最后自己放目标 |
| 支线 | [模仿学习和逆向 RL](https://wuliubao.github.io/bandit-to-rlhf/branch-imitation.html) | 接在第7层后面。没有分数，只有高手的示范。悬空的弯路上照抄老司机，题都做对了，自己开却越错越远；DAgger 让学生开、老师在旁边标，几轮就好；示范时推他一把，一圈就够。花园里只看园丁的脚印，用最大熵反推出每种地面值多少分，换一张地图照样会走，照抄的就不行 |
| 支线 | [离线强化学习：BCQ 和 CQL](https://wuliubao.github.io/bandit-to-rlhf/branch-offline.html) | 接在第7层后面，也用到支线 模仿学习里的照抄。悬空的石廊上走过两拨人，一拨从西门去北亭，一拨从南码头去东塔，只有东塔有分，没有人从西门走到过东塔。只看旧记录、不许再试：照抄跟着人多的上了北亭；直接套第7层的 DQN，没人走过的方向猜得最高，分滚到几十上百，一走就掉下去；BCQ 不许挑没人走过的，CQL 把没人走过的分压低，两拨人的路就接起来了 |

主线、汇总层和四条支线都做完了。完整路线和每层的设计在 [docs/plan.md](docs/plan.md)，排法参照极客时间《强化学习快速入门与实战》和强化学习 3D 实验台。

## 风格和组件库

环境借纪念碑谷的造型（等距视角、悬浮石岛、石柱、台阶，绿色小球是智能体），计算沿用[从 y = kx + b 到 Transformer](https://github.com/wuliubao/kxb-to-transformer) 那套深色科幻风（方块墙、发光连线、飞行粒子、分步讲解、公式和代码面板）。两边的颜色含义一致：冰蓝是正、琥珀橙是负，越亮、越高绝对值越大。

两个组件库都在 [wuliubao/skills](https://github.com/wuliubao/skills) 仓库，这里放的是同一版的副本：

- `nnviz/`：nnviz v1.1.0
- `mvworld/`：mvworld v2.0.0

## 本地运行

不需要构建。每个页面是一个 HTML 文件，共用 `nnviz/` 和 `mvworld/` 里的组件库。在仓库目录里起一个静态服务器：

```bash
python3 -m http.server 8000
```

然后打开 http://localhost:8000 。直接双击 HTML 文件也能看。页面会从 CDN 加载 three.js r128、KaTeX 0.16.9 和 Google 字体，需要联网。

## 参考实现

`ref/` 里是每一层的 Python 参考实现。随机数和页面里的 `NV.rng`、`NV.gauss` 一模一样（mulberry32 加 Box-Muller），页面的 JS 逐行照着写，每一局的回报、步数和 Python 一样（权重这类中间数偶尔在小数第 15 位左右有差别；第8到第13层按概率抽动作，这点差别跑久了可能被放大，见 docs/plan.md）；小实验用的种子也是用它挑的。

```bash
cd ref
python layer0.py       # 第0层：增量更新和样本平均一致，ε-贪心跑 500 次
python layer1.py       # 第1层：三种方法各跑一次，再各跑 200 次比平均后悔值
python layer1_ctr.py   # 第1层第3步：换成课程的点击率例子，UCB 的 c 要跟着改（需要 NumPy）
python layer2.py       # 第2层：走廊上的精确 V，打滑时每局的回报
python layer3.py       # 第3层：策略评估、策略迭代、价值迭代，换每步的奖励看箭头怎么变
python layer4.py       # 第4层：蒙特卡洛和 TD 吃同一批经历，不同 α 下的平均误差
python layer5.py       # 第5层：Q-learning 和 SARSA 在悬崖行走上各跑 500 局，学到的路和 100 次平均回报
python layer6.py       # 第6层：线性近似的 Q-learning，σ = 0.6、查表、太宽、换成 SARSA、地面不滑各跑 300 局和 100 次平均（要两分钟左右）
python layer6.py table # 第6层：把石板切成 1 × 1、2 × 2、4 × 4、8 × 8 再查表，和 32 个特征比（各 30 次、每次 3000 局，要几分钟）
python layer7.py       # 第7层：DQN、拿掉目标网络、只拿最近 32 条、拿掉回放、两样都拿掉，各跑 300 局，加上 max 高估的小算例（纯 Python 手写的网络，要几分钟）
python layer7_variants.py  # 第7层：Double 和 Dueling 各跑 20 次（要十几分钟到半小时；加一个数字只跑前几个种子）
python layer8.py       # 第8层：REINFORCE 默认设置、减去平均、整局总回报、步子太大、地面不滑各跑 20 次 × 600 局，加上小走廊的坡度（要几分钟；加一个数字只跑前几个种子）
python layer9.py       # 第9层：Actor-Critic 默认设置、不同的 λ、走一步学一步、走完一局再学、Critic 不学或学得很慢，各跑 20 次 × 600 局，加上优势估计的偏差和方差（要几分钟；加一个数字只跑前几个种子）
python layer10.py      # 第10层：小走廊上用旧数据估别的走法，同一批反复学 40 遍，TRPO 用不同的 δ 走一步，再把 7 种学法各跑 10 次 × 600 局（要几分钟；加一个数字只跑前几个种子）
python layer11.py      # 第11层：第10层那一批裁剪、不裁剪各反复学 40 遍，石板路 5 种设置各跑 10 次 × 600 局，小车立杆 3 种设置各跑 10 次 × 2 万步（要十来分钟；加一个数字只跑前几个种子）
python layer12.py      # 第12层：预训练、微调以后各写一遍，奖励模型判对多少，PPO 用 5 种 β 各跑 2 次 × 60 轮，再考 200 个没用过的上句（需要 NumPy，一分钟左右；后面的数字是跑几个种子）
python layer13.py      # 第13层：DPO 用 5 种设置各学到 512 步，GRPO 用奖励模型打分 7 种、按规矩打分 2 种设置各跑 60 轮，各跑 2 次，考同样 200 个上句（需要 NumPy，两三分钟；后面的数字是跑几个种子）
python summary.py      # 汇总层：七种学法在同一条石板路上各走 3 万步，每 1,000 步考一次，各跑 3 次（两分钟左右；加一个数字是跑几个种子）；里面的 choose() 就是那张选型图
python mcts.py         # 支线 MCTS：井字棋三个局面，带树、c = 0、不带树各搜 20 次看选对几次；四子棋三组对打各 20 局（半分钟左右）
python ddpg.py         # 支线 DDPG：默认设置 1 万步，γ = 0.99 用和不用目标网络各 5 千步，各 3 个种子（需要 NumPy，一分钟以内；后面的数字是跑几个种子）
python ddpg_compare.py # 支线 DDPG：同一条机械臂，和切成格子的 DQN、PPO、TD3，还有拿掉一样零件的几种比（需要 NumPy，几分钟；后面的数字是跑几个种子）
python imitation.py    # 支线 模仿学习：照抄、推一把、换成雷达、DAgger 四轮，花园反推再换图，各 3 个种子（需要 NumPy，半分钟左右；后面的数字是跑几个种子）
python imitation_stats.py road  # 支线 模仿学习：20 组随机数的统计，road、dagger、garden 三部分分开跑（需要 NumPy，几十秒到十分钟）
python offline.py      # 支线 离线强化学习：照抄、离线 DQN、BCQ、CQL，各 3 个种子（需要 NumPy，半分钟左右；后面的数字是跑几个种子）
python offline_stats.py main    # 支线 离线强化学习：20 组随机数的统计，main、knobs、data、eyes、bold 五部分分开跑（需要 NumPy，每部分两三分钟到十来分钟）
```

`ref/ddpg_torch.py` 是支线 DDPG 页面里那段 PyTorch 代码，能直接跑。`ref/layer12_torch.py` 和 `ref/layer13_torch.py` 是第12、13层页面里那几段 PyTorch 代码的底子，接在它们后面就能跑。

## 第12、13层的数据

`rlhf/rlhf-data.js` 是第12层的小模型和数据（字表、2,600 副对句、标注对、几份权重，680 KB），`rlhf/layer13-data.js` 是第13层多用的几份中途的策略（310 KB）。对句和预训练用的诗文来自 [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry)（MIT 许可，诗文是公有领域），繁体转成了简体。想自己重新做一份：

```bash
cd rlhf
git clone --depth 1 https://github.com/chinese-poetry/chinese-poetry
pip install torch numpy opencc-python-reimplemented
python pretrain.py chinese-poetry/全唐诗   # 预训练，写出 base.json（CPU 上七八分钟）
python make_data.py                        # 微调、标注、奖励模型，写出 rlhf-data.js
python make13.py                           # 第13层的 DPO 和 GRPO，写出 layer13-data.js
```
