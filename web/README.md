# Tianji Agent 控制台

工作台从 [index.html](index.html) 和 [main.js](src/main.js) 启动，通过 hash 切换面板。主任务页发布任务操作和实时状态，其他面板按需加载。

| 目录 | 内容 |
| --- | --- |
| [shell](src/shell/) | 导航、面板挂载和可见性 |
| [task](src/task/) | 任务状态、规划参数、三相机面板和执行时钟 |
| [lab](src/lab/) | 实验文件夹、归档选择、事件、任务图、物体库、视频、碰撞场景与挂载回放 |
| [scene](src/scene/) | 仿真场景编辑器和 CAD 资产选择 |
| [geometry](src/geometry/) | 关节工作空间、碰撞球、抓姿和三维图层 |
| [shared](src/shared/) | 多个面板使用的 API、设备视图、事件、失败报告与执行证据 |

在本目录安装锁文件指定的依赖并运行 `pnpm build`。开发代理使用 `LUNA_DEV_BACKEND_URL`，默认后端为 8351 端口。部署说明见[项目首页](../README.md)，回放操作见[实验室手册](../docs/experiments.md)。[历次界面改动](../docs/history/console-notes.md)
