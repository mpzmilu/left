# Demo Skill 参考指南

## 概述

本技能用于演示 Agent 框架的 Skill 系统。

## 文件结构

```
skills/demo-skill/
├── SKILL.md          # 技能清单（frontmatter + 指令）
├── references/       # 参考资源目录
│   └── guide.md      # 本文件
└── scripts/          # 可执行脚本目录
    └── hello.py      # 演示脚本
```

## 四阶段加载

1. **Advertise** — 扫描技能目录，生成摘要
2. **Load** — LLM 调用 load_skill 获取完整指令
3. **Read** — 读取 references/ 资源
4. **Execute** — 运行 scripts/ 脚本

## 版本历史

- v1.0.0: 初始版本
