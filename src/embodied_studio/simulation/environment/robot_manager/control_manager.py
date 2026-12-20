import queue


class MetaControl:  # Single control signal for one env step
    def __init__(self, control_info_dict=None):
        self.control_info_dict = control_info_dict if control_info_dict is not None else dict()

    def get_action(self, robot_manager, env_idx):
        def get_dict(control_info_key):
            position = self.control_info_dict[control_info_key]["position"]
            velocity = (
                self.control_info_dict[control_info_key]["velocity"]
                if "velocity" in self.control_info_dict[control_info_key]
                else 0
            )
            return {"position": position, "velocity": velocity}

        res = dict()
        obs_list = robot_manager.get_robot_obs_name()
        for key in obs_list:
            if key in self.control_info_dict.keys():
                robot = robot_manager.gripper_robot(key)
                if robot is not None:
                    # The jaw goal passes through as commanded: process_control_info limited its
                    # speed, and the drive's force cap bounds the squeeze.
                    primary = get_dict(key)["position"][0]
                    mimic = robot.gripper_move["mimic"]
                    res[key] = {
                        "position": [primary, primary * mimic[1] + mimic[2]],
                        "velocity": get_dict(key)["velocity"],
                    }
                else:
                    res[key] = get_dict(key)
            else:
                res[key] = None
        return res


class ControlSeq:  # Control sequence for one environment
    def __init__(self):
        self.control_seq = queue.Queue()

    def push(self, control_list):  # list
        for control_info in control_list:
            self.control_seq.put(MetaControl(control_info))  # list of dict

    def pop(self):
        assert not self.is_empty(), "The Control Seq is Empty"
        return self.control_seq.get()

    def is_empty(self):
        return self.control_seq.empty()


class ControlManager:  # Control sequences for all environments
    def __init__(self, num_envs, robot_manager):
        self.num_envs = num_envs
        self.robot_manager = robot_manager
        self.control_queue = [ControlSeq() for _ in range(self.num_envs)]  # create queue
        self.prev_control = [dict() for _ in range(self.num_envs)]

    def update_prev_control(self, env_idx, new_meta_ctrl: MetaControl):
        meta_ctrl_dict = new_meta_ctrl.get_action(self.robot_manager, env_idx)
        obs_list = self.robot_manager.get_robot_obs_name()
        for key in obs_list:
            if meta_ctrl_dict[key] is not None:
                self.prev_control[env_idx][key] = meta_ctrl_dict[key]

    def update_current_missing_ctrl_info(self, env_idx, new_meta_ctrl: MetaControl):
        meta_ctrl_dict = new_meta_ctrl.get_action(self.robot_manager, env_idx)
        obs_list = self.robot_manager.get_robot_obs_name()
        for key in obs_list:
            if meta_ctrl_dict[key] is None:
                meta_ctrl_dict[key] = self.prev_control[env_idx][key]
        return MetaControl(meta_ctrl_dict)

    def get_empty(self, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))
        result = []
        for i in range(self.num_envs):
            if i not in env_idx_list:
                while not self.control_queue[i].is_empty():
                    self.control_queue[i].pop()
            else:
                if self.control_queue[i].is_empty():
                    result.append(i)
        return result

    def push(self, env_idx_list, control_queue_list):
        assert len(env_idx_list) == len(control_queue_list), (
            f"[ERROR] Mismatching Input List Len: {len(env_idx_list)} != {len(control_queue_list)}"
        )
        for i_th in range(len(env_idx_list)):
            idx = env_idx_list[i_th]
            self.control_queue[idx].push(control_queue_list[i_th])

    def pop(self, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))
        empty_queue_list = self.get_empty(env_idx_list)
        assert len(empty_queue_list) == 0, f"[ERROR] Empty Control Queue: {empty_queue_list}"
        res = []
        for env_idx in range(self.num_envs):
            if env_idx not in env_idx_list:
                meta_ctrl = []
            else:
                meta_ctrl = self.control_queue[env_idx].pop()
                meta_ctrl = self.update_current_missing_ctrl_info(env_idx, meta_ctrl)
                self.update_prev_control(env_idx, meta_ctrl)
            res.append(meta_ctrl)
        return res

    def reset(self):  # clean all queue
        self.control_queue = [ControlSeq() for _ in range(self.num_envs)]  # create queue
        self.prev_control = [dict() for _ in range(self.num_envs)]
