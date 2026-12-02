"""Read the requested action, including older saved two-field instructions."""
import re


def task_text(instruction):
    text = instruction.strip()
    old_header = re.match(r'(?:场景|scene)[ \t]*[:：]', text, re.IGNORECASE)
    if old_header:
        body = text[old_header.end():].strip()
        header = re.search(r'(?:任务|\btask)[ \t]*[:：]', body, re.IGNORECASE)
        text = body[header.end():] if header else body.partition('\n')[2]
    else:
        text = re.sub(r'^(?:任务|task)[ \t]*[:：]', '', text, flags=re.IGNORECASE)
    if not any(c.isalnum() for c in text):
        raise ValueError('请输入机器人需要执行的任务。')
    return text.strip()
