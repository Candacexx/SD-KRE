import os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from collections import defaultdict

def find_files_with_substring(directory, substring):
    matches = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if substring in file:
                matches.append(os.path.join(root, file))
    return matches


def load_tensorboard_logs(path):
    # 添加文件等待逻辑
    # 添加文件等待逻辑
    import time
    import os
    import glob

    def wait_for_file(file_path, timeout=10):
        """等待文件完全可用"""
        start_time = time.time()
        while time.time() - start_time < timeout:
            if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
                try:
                    # 尝试打开文件确认可读
                    with open(file_path, 'rb') as f:
                        return True
                except (IOError, OSError):
                    pass
            time.sleep(0.5)
        return False

    # 如果传入的是目录路径，查找具体的TensorBoard文件
    if os.path.isdir(path):
        # 查找目录中的TensorBoard事件文件
        event_files = glob.glob(os.path.join(path, "events.out.tfevents.*"))
        if not event_files:
            print(f"Warning: No TensorBoard event files found in {path}")
            return defaultdict(list)
        # 使用最新的TensorBoard文件
        path = sorted(event_files)[-1]
        print(f"Found TensorBoard file: {path}")

    # 等待文件就绪
    if not wait_for_file(path):
        print(f"Warning: TensorBoard file {path} not ready after timeout")
        return defaultdict(list)

    # 原有的TensorBoard加载逻辑
    data = defaultdict(list)
    try:
        event_acc = EventAccumulator(path)
        event_acc.Reload()  # Load all data written so far

        for tag in event_acc.Tags()["scalars"]:
            events = event_acc.Scalars(tag)
            for event in events:
                data[tag].append(event.value)
    except Exception as e:
        print(f"Error loading TensorBoard logs from {path}: {e}")
        return defaultdict(list)

    return data


import importlib.util

def import_class_from_file(file_path, function_name):
    spec = importlib.util.spec_from_file_location("module.name", file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    
    function = getattr(module, function_name)
    return function