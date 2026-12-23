持续感知

较高频率，地分辨率的图片传给小脑

事件性的低频率，高分辨率甚至第三视角的图片传给电脑



持续动作

小脑流式输出动作，harness 和反射系统控制机械臂执行



大脑

6 luna xhigh

输出的是计划给小脑执行

大脑有较长的记忆

&nbsp;

小脑

6 luna low

快速把计划转译为动作指令

快速把异常警告给大脑

小脑的提示词有快速输出动作的转译指示，能不怎么思考就能从提示词得知机械臂的控制方法等



大小脑的联动

```mermaid
flowchart TD
    U[User] --> B[Brain · 深度推理]
    B -->|目标与约束| Q[Goal Queue]
    Q --> C[Cerebellum · 浅推理]
    C -->|Streaming Opcode| A[Action Queue]
    A --> E[Environment]
    E -->|视觉与传感器| C
    E --> S[World State]
    S --> B
    C -->|异常与决策请求| B
```



小脑的直觉机制

```mermaid
flowchart TD
    S[Observation] --> C[小脑 · 浅推理]
    C -->|ACT| A[输出流式动作]
    C -->|WAIT| W[等待新的有效感知]
    C -->|ALERT| H[唤醒大脑]

    A --> Q[Action Queue]
    Q --> E[Environment]
    E --> S
    W --> S

    H --> B[大脑 · 深度推理]
    B --> G[更新目标]
    G --> C

    style C fill:#d1fae5,stroke:#059669
    style B fill:#ede9fe,stroke:#7c3aed
    style H fill:#fee2e2,stroke:#dc2626
```



计划，动作队列

```mermaid
flowchart LR
    B[Brain] --> G[(Goal Queue)]
    G --> C[Cerebellum]
    C --> A[(Action Queue)]
    A --> M[Motion Controller]

    style B fill:#ede9fe,stroke:#7c3aed
    style C fill:#d1fae5,stroke:#059669
    style M fill:#dbeafe,stroke:#2563eb
```



大脑的激活机制

```mermaid
flowchart TD
    S[持续感知] --> C[小脑直觉]
    S --> R[确定性事件检测]

    C -->|ALERT| H[Wake Manager]
    R -->|计划失效| H
    R -->|紧急事件| Stop[本地停止并锁定]
    Stop --> H

    H --> D[合并重复事件]
    D --> P[打包当前状态与关键帧]
    P --> B[唤醒大脑]
    B --> G[新目标 / 恢复计划]

    style B fill:#ede9fe,stroke:#7c3aed
    style Stop fill:#fee2e2,stroke:#dc2626
```



&nbsp;

&nbsp;

&nbsp;

反射的设计

```mermaid
flowchart TD
    subgraph Mac["Mac · Rua Runtime"]
        B[大脑]
        C[小脑]
        Q[Action Queue]
        B --> C
        C --> Q
    end

    subgraph PC["Windows PC · ManiSkill"]
        E[Action Executor]
        R[Reflex Engine]
        M[Motion Controller]
        P[Physics Engine]
        S[Sensor State]

        E --> R
        R -->|允许执行| M
        M --> P
        P --> S
        S --> R
        R -->|异常时停止或修正| E
    end

    Q -->|LAN| E
    R -->|Event| C
    R -->|重大异常| B

    style R fill:#fee2e2,stroke:#dc2626,stroke-width:3px
    style B fill:#ede9fe,stroke:#7c3aed
    style C fill:#d1fae5,stroke:#059669
```