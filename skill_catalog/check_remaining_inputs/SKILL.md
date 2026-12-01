# check_remaining_inputs

每件交付并回到观测位后检查任务账本。有下一件时返回 success，全部交付时返回 empty。对于未指定数量的“全部”，没有已知余件时核对本次释放帧中的来源区域。视野不足时返回 unknown。
