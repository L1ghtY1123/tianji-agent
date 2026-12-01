# verify_release

核对本次动作、目标、执行臂及 Base 开爪反馈。动作后的实测 position_counts 大于 10000 即确认释放。开爪目标为 10050。

投盒交付另用同一开爪事件中实测的 TCP、盒 ID 和全开反馈结算。已发生的开爪独立记账，撤离失败时仍保留。其余任务的实际落点由 verify_placement 验收。
