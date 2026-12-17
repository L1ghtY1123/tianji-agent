# 算法客户端

四个客户端共用 [WebSocket 传输](websocket.py)。每个服务在首次调用时建立一条长连接，后续请求按顺序复用。网络消息统一使用 MessagePack。服务状态只供工作台显示。离线不会注销客户端，恢复后下次调用直接重新连接。Agent 不查询 Docker、不拉起算法容器，也不自动重试或降级到 HTTP。

| 算法 | 环境变量 | 默认地址 | 请求内容 |
| --- | --- | --- | --- |
| cuRoboV2-Fast | `LUNA_CUROBOV2FAST_URL` | `ws://127.0.0.1:8352` | 规划、碰撞场景、机器人几何 |
| SAM3 | `LUNA_SAM3_URL` | `ws://127.0.0.1:8362` | 分割 |
| GraspGen | `LUNA_GRASPGEN_URL` | `ws://127.0.0.1:8363` | 抓姿生成 |
| FoundationPose | `LUNA_FOUNDATIONPOSE_URL` | `ws://127.0.0.1:8365` | 位姿估计与跟踪 |

可以指定远端 `ws://` 或 `wss://` 服务。旧配置里的 `http://`、`https://` 分别按 `ws://`、`wss://` 连接。对端需支持 `tianji-algorithm.v2`。连接失败时客户端报告服务不可用。已连接的服务可以为不存在的路径返回 `404`。依赖该调用的任务按原有错误处理规则执行。

在工作台展开对应算法，只填写一个 WebSocket 地址并保存。地址从 Agent 所在网络解析。保存操作调用 `POST /api/algorithms/{name}`，请求体只有 `{"url":"ws://主机:端口"}`。运行中或有算法请求尚未完成时返回 `409`。各算法的地址保存在 `data/settings/algorithms.json`，优先于环境变量。更换地址会释放对应的旧连接。

[RPC 客户端](rpc_client.py) 自动协商子协议，发送带 `request_id`、`method`、`params` 的二进制请求。可接收同编号的 `progress` 阶段消息，以 `result` 或 `error` 结束。现有 Python 客户端的数据格式转换保留在本地适配层。

## 客户端来源

| 算法 | Agent 调用的入口 | 交付方式 |
| --- | --- | --- |
| cuRoboV2-Fast | [规划客户端](curobov2fast/client.py)、[机器人几何客户端](curobov2fast/robot_geometry.py) | 本仓库的 Python 客户端。数据契约、ESDF 编码和轨迹插值与接口放在同一个目录。 |
| FoundationPose | [CAD 位姿估计](../cad/tracking.py) | [foundationpose/](foundationpose/) 中的发布 wheel |
| GraspGen | [候选抓姿请求](../planning/services.py) | [graspgen/](graspgen/) 中的发布 wheel |
| SAM3 | [图像分割请求](../perception/pipeline.py) | [sam3/](sam3/) 中的发布 wheel |

[客户端清单](clients.json) 记录三个 wheel 的路径与 SHA-256，以及 cuRoboV2-Fast 的源码入口。Agent 的镜像安装这些客户端。四个服务进程、GPU 推理和模型权重由相邻的 tianji-algorithms 仓库管理。
