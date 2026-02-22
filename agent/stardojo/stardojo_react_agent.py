import os
import atexit
import ast
import json
import random
import math
import datetime as dt
import re
from typing import Dict, Any
from copy import deepcopy


from stardojo.utils.dict_utils import kget
from stardojo.utils.string_utils import replace_unsupported_chars
from stardojo import constants
from stardojo.log import Logger
from stardojo.config import Config
from stardojo.memory import LocalMemory
from stardojo.provider.llm.llm_factory import LLMFactory
from stardojo.environment.skill_registry_factory import SkillRegistryFactory
from stardojo.environment.ui_control_factory import UIControlFactory
from stardojo.gameio.io_env import IOEnvironment
from stardojo.gameio.game_manager import GameManager
from stardojo.planner.stardew_planner import StardewPlanner
from log_processor import process_log_messages
from stardojo.utils.file_utils import read_resource_file
from env.stardew_env import *
import logging
from env.env_constants import *

from stardojo.provider import (
    StardewSelfReflectionPostprocessProvider,
    StardewSelfReflectionProvider,
    StardewSelfReflectionPreprocessProvider,
    StardewTaskInferencePostprocessProvider,
    StardewTaskInferencePreprocessProvider,
    StardewTaskInferenceProvider,
    SkillCurationProvider,
    AugmentProvider
)

config = Config()
logger = Logger()
io_env = IOEnvironment()

logging.basicConfig(
    filename='app.log',          # log
    filemode='a',                # additional mode
    format='%(asctime)s - %(levelname)s - %(message)s',  # format of log
    datefmt='%Y-%m-%d %H:%M:%S', # time format
    level=logging.INFO           # logs (DEBUG, INFO, WARNING, ERROR, CRITICAL)
)

class PipelineRunner():

    def __init__(self,
                 llm_provider_config_path: str,
                 embed_provider_config_path: str,
                 task_description: str,
                 use_self_reflection: bool = False,
                 use_task_inference: bool = False,
                 envConfig = None,
                 max_turn_count = None,
                 log_dir_name = None):

        self.llm_provider_config_path = llm_provider_config_path
        self.embed_provider_config_path = embed_provider_config_path

        self.task_description = task_description
        self.original_task_description = task_description
        self.use_self_reflection = use_self_reflection
        self.use_task_inference = use_task_inference

        if envConfig is not None:
            config.load_env_config(envConfig)
        if max_turn_count is not None:
            config.max_turn_count = max_turn_count
        if log_dir_name is not None:
            config.set_work_dir_base(log_dir_name)
            config._set_dirs()

        # config.work_dir =
        config.set_logger_dirs()
        self.use_super_igor_planner = os.getenv("STARDOJO_USE_SUPERIGOR", "0") == "1"
        self.zero_shot_planner = os.getenv("STARDOJO_ZERO_SHOT", "0") == "1"
        self.strict_skills = os.getenv("STARDOJO_STRICT_SKILLS", "0") == "1"
        self.subtask_as_task = os.getenv("STARDOJO_SUBTASK_AS_TASK", "1") == "1"
        self.plan_round_robin = os.getenv("STARDOJO_PLAN_ROUND_ROBIN", "1") == "1"
        self.plan_bank_path = os.getenv("STARDOJO_PLAN_BANK_PATH", "")
        self.plan_score_path = os.getenv("STARDOJO_PLAN_SCORE_PATH", "./runs/plan_scores.json")
        self.plan_dynamic_bank_path = os.getenv("STARDOJO_PLAN_DYNAMIC_BANK_PATH", "./runs/plan_bank_dynamic.json")
        self.trajectory_log_path = os.getenv("STARDOJO_TRAJECTORY_LOG_PATH", "./runs/trajectory_log.jsonl")
        self.invalid_step_log_path = os.getenv("STARDOJO_INVALID_STEP_LOG_PATH", "./runs/invalid_steps.jsonl")
        self.plan_explore = float(os.getenv("STARDOJO_PLAN_EXPLORE", "0.2"))
        self.plan_bank: Dict[str, list[str]] = {}
        self.plan_scores: Dict[str, Dict[str, Dict[str, float]]] = {}
        self.plan_rr_state: Dict[str, Dict[str, Any]] = {}
        self.current_plan_task: str | None = None
        self.current_plan_text: str | None = None
        self.current_plan_steps: list[str] = []
        self.current_plan_idx: int = 0
        self.current_subgoal: str = ""
        self.pending_subgoal_advance: bool = False
        self.episode_actions: list[str] = []
        self.episode_subgoals: list[str] = []
        self.episode_return: float = 0.0
        self.episode_progress_hits: int = 0
        self._load_plan_bank()
        self._load_plan_scores()

        # Init internal params
        self.set_internal_params()

    def get_config(self):
        return config

    def reconfigure_root_logger(self, port=None, task=None):
        logger._configure_root_logger(port=port, task=task)
        return logger

    def set_internal_params(self, *args, **kwargs):

        self.provider_configs = config.provider_configs

        # Init LLM and embedding provider(s)
        lf = LLMFactory()
        self.llm_provider, self.embed_provider = lf.create(self.llm_provider_config_path,
                                                           self.embed_provider_config_path)

        srf = SkillRegistryFactory()
        srf.register_builder(config.env_short_name, config.skill_registry_name)
        self.skill_registry = srf.create(config.env_short_name, skill_configs=config.skill_configs,
                                         embedding_provider=self.embed_provider)

        ucf = UIControlFactory()
        ucf.register_builder(config.env_short_name, config.ui_control_name)
        self.env_ui_control = ucf.create(config.env_short_name)

        # Init game manager
        self.gm = GameManager(env_name=config.env_name,
                              embedding_provider=self.embed_provider,
                              llm_provider=self.llm_provider,
                              skill_registry=self.skill_registry,
                              ui_control=self.env_ui_control,
                              )

        self.memory = LocalMemory()

        # Init planner
        self.planner = StardewPlanner(llm_provider=self.llm_provider,
                                   planner_params=config.planner_params,
                                   frame_extractor=None,
                                   icon_replacer=None,
                                   object_detector=None,
                                   use_self_reflection=True,
                                   use_task_inference=True)

        if self.zero_shot_planner:
            # Swap to compact zero-shot action prompt to reduce tokens/latency.
            zero_shot_template = read_resource_file("./res/stardew/prompts/templates/action_planning_zeroshot.prompt")
            self.planner.action_planning_.template = zero_shot_template
            logger.write("Zero-shot action planning mode enabled.")

        # Init skill library
        skills = self.gm.retrieve_skills(query_task=self.task_description,
                                         skill_num=config.skill_configs[constants.SKILL_CONFIG_MAX_COUNT],
                                         screen_type=constants.GENERAL_GAME_INTERFACE)

        self.skill_library = self.gm.get_skill_information(skills, config.skill_library_with_code)

        self.memory.update_info_history({"skill_library": self.skill_library})

        self.provider_configs = config.provider_configs

        # Init checkpoint path
        self.checkpoint_path = os.path.join(config.work_dir, 'checkpoints')
        os.makedirs(self.checkpoint_path, exist_ok=True)

        self.augment = AugmentProvider()
        self.augment_methods = [
            self.augment
        ]

        self.self_reflection_preprocess = StardewSelfReflectionPreprocessProvider(gm=self.gm,
                                                                                  augment_methods=self.augment_methods)
        self.self_reflection = StardewSelfReflectionProvider(planner=self.planner, gm=self.gm)
        self.self_reflection_postprocess = StardewSelfReflectionPostprocessProvider(gm=self.gm)

        self.task_inference_preprocess = StardewTaskInferencePreprocessProvider(gm=self.gm)
        self.task_inference = StardewTaskInferenceProvider(planner=self.planner, gm=self.gm)
        self.task_inference_postprocess = StardewTaskInferencePostprocessProvider(gm=self.gm)

        init_params = {
            "task_description": self.task_description,
            "skill_library": self.skill_library,
            "exec_info": {
                "errors": False,
                "errors_info": ""
            },
            "action": "",
            "action_planning_reasoning": "",
            "self_reflection_reasoning": "",
            "summarization": "",
            # "toolbar_information": None,
            "subtask_description": "",
            "subtask_reasoning": "",
        }

        self.memory.update_info_history(init_params)

    def pipeline_shutdown(self):

        self.gm.cleanup_io()
        # self.video_recorder.finish_capture()

        log = process_log_messages(config.work_dir)

        with open(config.work_dir + f'/logs/{self.task_description}_log.md', 'a', encoding='utf-8') as f:
            log = replace_unsupported_chars(log).replace('\ufeff', '')
            f.write(log)

        logger.write('>>> Markdown generated.')
        logger.write('>>> Bye.')
        self._save_plan_scores()
        self._save_dynamic_plan_bank()

    def skill_curation(self):
        all_generated_actions = self.memory.get_recent_history("all_generated_actions", k=1)[0]

        for extracted_skills in all_generated_actions:
            extracted_skills = extracted_skills['values']
            for extracted_skill in extracted_skills:
                self.gm.add_new_skill(skill_code=extracted_skill['code'])

        skills = self.gm.retrieve_skills(query_task=self.task_description,
                                         skill_num=config.skill_configs[constants.SKILL_CONFIG_MAX_COUNT],
                                         screen_type=constants.GENERAL_GAME_INTERFACE)

        self.skill_library = self.gm.get_skill_information(skills, config.skill_library_with_code)

        self.memory.update_info_history({"skill_library": self.skill_library})

    def run_self_reflection(self):

        logger.write("Stardew Self Reflection Preprocess")

        # 1. Prepare the parameters to call llm api
        self.self_reflection_preprocess()

        # 2. Call llm api for self reflection
        response = self.self_reflection()

        # 3. Postprocess the response
        self.self_reflection_postprocess(response)

    def run_task_inference(self):

        logger.write("Stardew Task Inferrence")

        # 1. Prepare the parameters to call llm api
        self.task_inference_preprocess()

        # 2. Call llm api for task inference
        response = self.task_inference()

        # 3. Postprocess the response
        self.task_inference_postprocess(response)
        
        
        
    def run_action_planning(self, obs, image_obs = True):
        '''
        add text_observation's memory segmentation
        '''
    

        # 1. Prepare the parameters to call llm api
        logger.write("Stardew Action Planning Preprocess")

        prompts = [
            # "Now, I will give you five screenshots for decision making."
            # "This screenshot is five steps before the current step of the game",
            # "This screenshot is three steps before the current step of the game",
            # "This screenshot is two steps before the current step of the game",
            #"This screenshot is the previous step of the game. The blue band represents the left side and the yellow band represents the right side.",
            #"This screenshot is the current step of the game. The blue band represents the left side and the yellow band represents the right side."
            "This screenshot is the previous step of the game.",
            "This screenshot is the current step of the game."
        ]

        if image_obs:
            self.memory.update_info_history({"image": obs[constants.IMAGES_INPUT_TAG_NAME][0][constants.IMAGE_PATH_TAG_NAME]}) # get image
            image_memory = self.memory.get_recent_history("image", k=config.action_planning_image_num)

            image_introduction = []
            for i in range(len(image_memory), 0, -1):
                image_introduction.append(
                    {
                        "introduction": prompts[-i],
                        "path": image_memory[-i] if image_obs else "", # "" if you don't use image
                        "assistant": ""
                    })
                processed_params = {
                    "image_introduction": image_introduction,
                    "toolbar_information": obs['inventory'],
                }
        
        processed_params.update(obs)

        self.memory.update_info_history(processed_params)



        # 2. Call llm api for action planning
        params = deepcopy(self.memory.working_area)
        data = self.planner.action_planning(input=params)
        response = data['res_dict']
        del params

        # 3. Postprocess the response
        logger.write("Stardew Action Planning Postprocess")

        processed_response = deepcopy(response)

        skill_steps = []
        if 'actions' in response:
            skill_steps = response['actions']

        action_planning_reasoning = response.get('reasoning', '')
        skill_steps, advance_subgoal = self._extract_subtask_advance_signal(skill_steps, action_planning_reasoning)
        valid_arg_steps, invalid_arg_steps = self._split_valid_action_args(skill_steps)
        if invalid_arg_steps:
            self._append_invalid_steps_log(
                source="planner_invalid_args",
                task=self.task_description,
                invalid_steps=invalid_arg_steps,
                raw_steps=skill_steps,
            )
        skill_steps = valid_arg_steps
        if self.use_super_igor_planner and self.subtask_as_task and advance_subgoal:
            self.pending_subgoal_advance = True

        if skill_steps:
            skill_steps = [i for i in skill_steps if i != '']
        if not skill_steps:
            skill_steps = ['']

        if self.strict_skills:
            valid_steps, invalid_steps = self._split_valid_plan_steps(skill_steps)
            if invalid_steps:
                self._append_invalid_steps_log(
                    source="planner",
                    task=self.task_description,
                    invalid_steps=invalid_steps,
                    raw_steps=skill_steps,
                )
            skill_steps = valid_steps if valid_steps else ['']

        skill_steps = skill_steps[:config.number_of_execute_skills]

        if config.number_of_execute_skills > 1:
            actions = "[" + ",".join(skill_steps) + "]"
        else:
            actions = str(skill_steps[0])
        if self.use_super_igor_planner and self.subtask_as_task and advance_subgoal and actions == "":
            actions = "subtask_done()"
        if self.use_super_igor_planner and self.subtask_as_task and advance_subgoal:
            # Explicit control signal in logs so subtask switch is observable.
            if actions == "":
                actions = "subtask_done()"
            elif actions == "[]":
                actions = "[subtask_done()]"

        print("Actions", actions)
        print("Action Planning Reasoning\n", action_planning_reasoning)

        processed_response.update({
            "action": actions,
            "action_planning_reasoning": action_planning_reasoning,
            "skill_steps": skill_steps,
        })
        self.memory.update_info_history(processed_response)

        # 4. Execute the actions
        params = deepcopy(self.memory.working_area)

        skill_steps = params.get("skill_steps", [])

        exec_info = self.gm.execute_actions(skill_steps)

        res_params = {
            "exec_info": exec_info,
        }

        self.memory.update_info_history(res_params)

        del params

    def run_planning(self, obs, step_num, image_obs=True):
        '''
        add text_observation's memory segmentation
        '''

        # 1. Prepare the parameters to call llm api
        logger.write("Stardew Action Planning Preprocess")

        prompts = [
            # "Now, I will give you five screenshots for decision making."
            # "This screenshot is five steps before the current step of the game",
            # "This screenshot is three steps before the current step of the game",
            # "This screenshot is two steps before the current step of the game",
            # "This screenshot is the previous step of the game. The blue band represents the left side and the yellow band represents the right side.",
            # "This screenshot is the current step of the game. The blue band represents the left side and the yellow band represents the right side."
            "This screenshot is the previous step of the game.",
            "This screenshot is the current step of the game."
        ]

        if image_obs:
            self.memory.update_info_history(
                {"image": ["../" + image_path for image_path in obs["image_paths"]]})  # get image
            image_memory = self.memory.get_recent_history("image", k=config.action_planning_image_num)

            image_introduction = []
            for i in range(len(image_memory), 0, -1):
                image_introduction.append(
                    {
                        "introduction": prompts[-i],
                        "path": image_memory[-i] if image_obs else "",  
                        "assistant": ""
                    })

            processed_params = {
                "image_introduction": {IMAGES_INPUT_TAG_NAME: [{
                IMAGE_PATH_TAG_NAME: "../" + image_path for image_path in obs["image_paths"]
            }]},
                "toolbar_information": obs['inventory'],
            }

        else:
            processed_params = {
                "toolbar_information": obs['inventory']
            }
        processed_params.update(obs)
        if self.zero_shot_planner:
            # Keep only short, high-signal context for low-latency action generation.
            processed_params["history_summary"] = ""
            processed_params["self_reflection_reasoning"] = ""
            processed_params["action_planning_reasoning"] = ""
        if self.use_super_igor_planner and self.subtask_as_task and self.current_subgoal:
            # Keep subgoal as the effective task for low-level ReAct actor.
            processed_params["task_description"] = self.current_subgoal
            processed_params["superigor_original_task"] = self.original_task_description
            processed_params["subtask_description"] = self.current_subgoal

        self.memory.update_info_history(processed_params)

        if step_num != 0:
            if self.use_self_reflection:
                self.run_self_reflection()

            if self.use_task_inference:
                self.run_task_inference()

        # 2. Call llm api for action planning
        response = None
        has_plan_subgoal = False
        if self.use_super_igor_planner:
            has_plan_subgoal = self._run_plan_bank_action_planning(step_num)
            if self.subtask_as_task and not has_plan_subgoal:
                # Strict hierarchical mode: without a selected subgoal, do noop.
                # Do not fall back to original task-driven planning.
                response = {
                    "actions": [""],
                    "reasoning": "superIgor plan-bank policy: no active subgoal -> noop"
                }

        params = deepcopy(self.memory.working_area)
        if response is None:
            data = self.planner.action_planning(input=params)
            response = data['res_dict']
        del params

        # 3. Postprocess the response
        logger.write("Stardew Action Planning Postprocess")

        processed_response = deepcopy(response)

        skill_steps = []
        if 'actions' in response:
            skill_steps = response['actions']

        action_planning_reasoning = response.get('reasoning', '')
        skill_steps, advance_subgoal = self._extract_subtask_advance_signal(skill_steps, action_planning_reasoning)
        if self.use_super_igor_planner and self.subtask_as_task and advance_subgoal:
            self.pending_subgoal_advance = True

        if skill_steps:
            skill_steps = [i for i in skill_steps if i != '']
        if not skill_steps:
            skill_steps = ['']

        skill_steps = skill_steps[:config.number_of_execute_skills]

        if config.number_of_execute_skills > 1:
            actions = "[" + ",".join(skill_steps) + "]"
        else:
            actions = str(skill_steps[0])

        print("Actions", actions)
        print("Action Planning Reasoning\n", action_planning_reasoning)
        logging.log(logging.INFO, f"Action Planning Reasoning\n {action_planning_reasoning}")
        if self.use_super_igor_planner and self.subtask_as_task and advance_subgoal:
            logging.log(logging.INFO, "Subtask advance signal detected -> switch to next subtask on next step.")

        pre_energy = self.memory.get_recent_history("energy", k=1)[0]
        pre_money = self.memory.get_recent_history("money", k=1)[0]
        pre_health = self.memory.get_recent_history("health", k=1)[0]

        processed_response.update({
            "action": actions,
            "pre_action": skill_steps[0],
            "pre_energy": pre_energy,
            "pre_money": pre_money,
            "pre_health": pre_health,
            "action_planning_reasoning": action_planning_reasoning,
            "pre_decision_making_reasoning": action_planning_reasoning,
            "skill_steps": skill_steps,
            "subtask_advance_signal": advance_subgoal,
        })
        self.memory.update_info_history(processed_response)

        # 4. Execute the actions
        params = deepcopy(self.memory.working_area)

        skill_steps = params.get("skill_steps", [])

        del params

        return skill_steps

    def report_step_feedback(self, reward: float, progress_hit: bool, action: str | None = None) -> None:
        self.episode_return += float(reward)
        if progress_hit:
            self.episode_progress_hits += 1
        if action:
            self.episode_actions.append(str(action))

    def report_episode_result(
        self,
        success: bool,
        episode_return: float | None = None,
        progress_hits: int | None = None,
        trajectory: list[str] | None = None,
    ) -> None:
        task = self.current_plan_task
        plan = self.current_plan_text

        used_return = float(self.episode_return if episode_return is None else episode_return)
        used_progress_hits = int(self.episode_progress_hits if progress_hits is None else progress_hits)
        used_traj = list(self.episode_actions if trajectory is None else trajectory)
        used_subgoals = list(self.episode_subgoals)

        if task and plan:
            if task not in self.plan_scores:
                self.plan_scores[task] = {}
            if plan not in self.plan_scores[task]:
                self.plan_scores[task][plan] = {
                    "trials": 0,
                    "successes": 0,
                    "sum_return": 0.0,
                    "sum_progress_hits": 0.0,
                }
            stats = self.plan_scores[task][plan]
            stats["trials"] = int(stats.get("trials", 0)) + 1
            stats["successes"] = int(stats.get("successes", 0)) + (1 if success else 0)
            stats["sum_return"] = float(stats.get("sum_return", 0.0)) + used_return
            stats["sum_progress_hits"] = float(stats.get("sum_progress_hits", 0.0)) + used_progress_hits

            if success and used_traj:
                derived_plan = repr(used_traj)
                if derived_plan not in self.plan_bank.get(task, []):
                    if task not in self.plan_bank:
                        self.plan_bank[task] = []
                    self.plan_bank[task].append(derived_plan)
                    self._save_dynamic_plan_bank()

        self._append_trajectory_log(
            task=task,
            selected_plan=plan,
            success=success,
            episode_return=used_return,
            progress_hits=used_progress_hits,
            trajectory=used_traj,
            subgoals=used_subgoals,
        )
        self._save_plan_scores()
        self.current_plan_task = None
        self.current_plan_text = None
        self.current_plan_steps = []
        self.current_plan_idx = 0
        self.current_subgoal = ""
        self.pending_subgoal_advance = False
        self.episode_actions = []
        self.episode_subgoals = []
        self.episode_return = 0.0
        self.episode_progress_hits = 0

    def _run_plan_bank_action_planning(self, step_num: int) -> bool:
        task = self.original_task_description
        plans = self.plan_bank.get(task, [])
        if not plans:
            self.current_subgoal = ""
            return False

        if step_num == 0 or not self.current_plan_steps:
            selected_plan = self._select_plan(task, plans)
            if not selected_plan:
                self.current_subgoal = ""
                return False
            self.current_plan_task = task
            self.current_plan_text = selected_plan
            self.current_plan_steps = self._plan_text_to_steps(selected_plan)
            self.current_plan_idx = 0
            self.pending_subgoal_advance = False

        if self.pending_subgoal_advance:
            self.current_plan_idx += 1
            self.pending_subgoal_advance = False

        if self.current_plan_idx >= len(self.current_plan_steps):
            self.current_subgoal = ""
            return False

        next_subgoal = self.current_plan_steps[self.current_plan_idx]

        # superIgor plan gives high-level guidance; low-level actions are generated by actor planner.
        new_subgoal = str(next_subgoal).strip()
        subgoal_changed = new_subgoal != self.current_subgoal
        self.current_subgoal = new_subgoal
        update_payload = {
            "subtask_description": self.current_subgoal,
            "subtask_reasoning": "superIgor plan-bank selected current subgoal",
        }
        if self.subtask_as_task and self.current_subgoal:
            update_payload["task_description"] = self.current_subgoal
            update_payload["superigor_original_task"] = self.original_task_description
        self.memory.update_info_history(update_payload)
        if self.current_subgoal and subgoal_changed:
            self.episode_subgoals.append(self.current_subgoal)

        return True

    def _select_plan(self, task: str, plans: list[str]) -> str:
        if self.plan_round_robin:
            return self._select_plan_round_robin(task, plans)

        task_scores = self.plan_scores.get(task, {})
        if random.random() < self.plan_explore:
            return random.choice(plans)

        best_plan = plans[0]
        best_score = -1.0
        for plan in plans:
            stats = task_scores.get(plan, {"trials": 0, "successes": 0, "sum_return": 0.0, "sum_progress_hits": 0.0})
            if stats["trials"] == 0:
                return plan
            trials = max(1, int(stats.get("trials", 0)))
            success_rate = float(stats.get("successes", 0)) / trials
            avg_return = float(stats.get("sum_return", 0.0)) / trials
            avg_progress = float(stats.get("sum_progress_hits", 0.0)) / trials
            score = 0.6 * success_rate + 0.3 * math.tanh(avg_return) + 0.1 * min(1.0, avg_progress / 3.0)
            if score > best_score:
                best_score = score
                best_plan = plan
        return best_plan

    def _select_plan_round_robin(self, task: str, plans: list[str]) -> str:
        """
        Per-task round-robin over plan options:
        - Each episode gets a different plan until options are exhausted.
        - Then a new shuffled cycle starts.
        """
        state = self.plan_rr_state.get(task)
        if not state:
            order = list(range(len(plans)))
            random.shuffle(order)
            state = {"order": order, "idx": 0}
            self.plan_rr_state[task] = state
        else:
            # Rebuild cycle if plan count changed.
            if max(state.get("order", [0])) >= len(plans):
                order = list(range(len(plans)))
                random.shuffle(order)
                state = {"order": order, "idx": 0}
                self.plan_rr_state[task] = state

        order = state["order"]
        idx = int(state["idx"])
        if idx >= len(order):
            order = list(range(len(plans)))
            random.shuffle(order)
            idx = 0
            state["order"] = order
            state["idx"] = 0

        chosen_plan = plans[order[idx]]
        state["idx"] = idx + 1
        return chosen_plan

    def _load_plan_bank(self) -> None:
        if not self.plan_bank_path:
            self._load_dynamic_plan_bank()
            return
        try:
            if os.path.exists(self.plan_bank_path):
                with open(self.plan_bank_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                instructions = data.get("instructions", {})
                for task_name, payload in instructions.items():
                    plan_options = payload.get("plan_options", [])
                    if isinstance(plan_options, list):
                        self.plan_bank[task_name] = [str(p) for p in plan_options if str(p).strip()]
        except Exception as e:
            logger.warn(f"Failed to load STARDOJO_PLAN_BANK_PATH: {e}")
        self._load_dynamic_plan_bank()

    def _load_plan_scores(self) -> None:
        path = self.plan_score_path
        if not path:
            return
        try:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                    if isinstance(raw, dict):
                        self.plan_scores = raw
                        for task, plans in self.plan_scores.items():
                            if not isinstance(plans, dict):
                                continue
                            for plan, stats in plans.items():
                                if not isinstance(stats, dict):
                                    plans[plan] = {
                                        "trials": 0,
                                        "successes": 0,
                                        "sum_return": 0.0,
                                        "sum_progress_hits": 0.0,
                                    }
                                    continue
                                stats.setdefault("trials", 0)
                                stats.setdefault("successes", 0)
                                stats.setdefault("sum_return", 0.0)
                                stats.setdefault("sum_progress_hits", 0.0)
        except Exception as e:
            logger.warn(f"Failed to load plan score file: {e}")
            self.plan_scores = {}

    def _save_plan_scores(self) -> None:
        path = self.plan_score_path
        if not path:
            return
        try:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.plan_scores, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warn(f"Failed to save plan score file: {e}")

    def _load_dynamic_plan_bank(self) -> None:
        path = self.plan_dynamic_bank_path
        if not path or not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            instructions = data.get("instructions", {})
            for task_name, payload in instructions.items():
                plan_options = payload.get("plan_options", [])
                if not isinstance(plan_options, list):
                    continue
                if task_name not in self.plan_bank:
                    self.plan_bank[task_name] = []
                for p in plan_options:
                    ps = str(p).strip()
                    if ps and ps not in self.plan_bank[task_name]:
                        self.plan_bank[task_name].append(ps)
        except Exception as e:
            logger.warn(f"Failed to load dynamic plan bank: {e}")

    def _save_dynamic_plan_bank(self) -> None:
        path = self.plan_dynamic_bank_path
        if not path:
            return
        try:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            instructions = {}
            for task_name, plans in self.plan_bank.items():
                instructions[task_name] = {"plan_options": plans}
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"instructions": instructions}, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warn(f"Failed to save dynamic plan bank: {e}")

    def _append_trajectory_log(
        self,
        task: str | None,
        selected_plan: str | None,
        success: bool,
        episode_return: float,
        progress_hits: int,
        trajectory: list[str],
        subgoals: list[str],
    ) -> None:
        path = self.trajectory_log_path
        if not path:
            return
        try:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            rec = {
                "timestamp": dt.datetime.utcnow().isoformat() + "Z",
                "task": task,
                "selected_plan": selected_plan,
                "success": bool(success),
                "episode_return": float(episode_return),
                "progress_hits": int(progress_hits),
                "trajectory": list(trajectory),
                "subgoals": list(subgoals),
            }
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warn(f"Failed to append trajectory log: {e}")

    def _plan_text_to_steps(self, text: str) -> list[str]:
        t = str(text).strip()
        try:
            parsed = ast.literal_eval(t)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
        steps = [line.strip() for line in t.splitlines() if line.strip()]
        return steps

    def _extract_subtask_advance_signal(self, skill_steps: list[str], reasoning: str) -> tuple[list[str], bool]:
        """
        Parse actor-produced control signal for hierarchical plan progression.
        Supported signals:
        - pseudo action: subtask_done()
        - reasoning marker: [SUBTASK_DONE]
        """
        advance = False
        filtered_steps: list[str] = []

        for step in skill_steps or []:
            s = str(step).strip()
            norm = s.replace(" ", "").lower()
            if (
                norm.startswith("subtask_done(")
                or norm == "subtask_done"
                or norm.startswith("subtask_complete(")
                or norm == "subtask_complete"
                or norm.startswith("next_subtask(")
                or norm == "next_subtask"
                or norm.startswith("done(")
                or norm == "done"
            ):
                advance = True
                continue
            filtered_steps.append(s)

        reasoning_l = str(reasoning).lower()
        # Explicit marker remains the highest-priority signal.
        if "[subtask_done]" in reasoning_l:
            advance = True
        else:
            # Fallback textual cues from free-form reasoning.
            textual_done_markers = [
                "subtask completed",
                "sub-task completed",
                "subtask done",
                "move to next subtask",
                "switch to next subtask",
                "current subtask is complete",
                "completed current subtask",
                "РїРѕРґР·Р°РґР°С‡Р° РІС‹РїРѕР»РЅРµРЅР°",
                "РїРѕРґР·Р°РґР°С‡Р° Р·Р°РІРµСЂС€РµРЅР°",
                "РїРµСЂРµР№С‚Рё Рє СЃР»РµРґСѓСЋС‰РµР№ РїРѕРґР·Р°РґР°С‡Рµ",
                "РїРµСЂРµС…РѕР¶Сѓ Рє СЃР»РµРґСѓСЋС‰РµР№ РїРѕРґР·Р°РґР°С‡Рµ",
                "С‚РµРєСѓС‰Р°СЏ РїРѕРґР·Р°РґР°С‡Р° РІС‹РїРѕР»РЅРµРЅР°",
            ]
            if any(m in reasoning_l for m in textual_done_markers):
                advance = True

        return filtered_steps, advance

    def _split_valid_action_args(self, steps: list[str]) -> tuple[list[str], list[str]]:
        """
        Reject actions with invalid arguments; do not auto-correct.
        """
        valid: list[str] = []
        invalid: list[str] = []
        valid_dirs = {"up", "down", "left", "right"}

        for step in steps or []:
            text = str(step).strip()
            if not text:
                valid.append(text)
                continue
            try:
                tree = ast.parse(text, mode="eval")
                call = tree.body
                if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                    valid.append(text)
                    continue
                fn = call.func.id

                if fn == "move":
                    x_val = None
                    y_val = None
                    if len(call.args) >= 2:
                        x_val = self._safe_eval_ast_value(call.args[0])
                        y_val = self._safe_eval_ast_value(call.args[1])
                    for kw in call.keywords:
                        if kw.arg == "x":
                            x_val = self._safe_eval_ast_value(kw.value)
                        elif kw.arg == "y":
                            y_val = self._safe_eval_ast_value(kw.value)
                    if not isinstance(x_val, (int, float)) or not isinstance(y_val, (int, float)):
                        invalid.append(text)
                        continue
                    x_int = int(round(x_val))
                    y_int = int(round(y_val))

                if fn in {"use", "interact"}:
                    d_val = None
                    if len(call.args) >= 1:
                        d_val = self._safe_eval_ast_value(call.args[0])
                    for kw in call.keywords:
                        if kw.arg == "direction":
                            d_val = self._safe_eval_ast_value(kw.value)
                    if str(d_val).lower() not in valid_dirs:
                        invalid.append(text)
                        continue

                valid.append(text)
            except Exception:
                invalid.append(text)
        return valid, invalid

    def _safe_eval_ast_value(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Name):
            return node.id
        try:
            return ast.literal_eval(node)
        except Exception:
            return None

    def _filter_valid_plan_steps(self, steps: list[str]) -> list[str]:
        valid_steps, _ = self._split_valid_plan_steps(steps)
        return valid_steps

    def _split_valid_plan_steps(self, steps: list[str]) -> tuple[list[str], list[str]]:
        valid_steps: list[str] = []
        invalid_steps: list[str] = []
        available_skills = set(getattr(self.skill_registry, "skills", {}).keys())
        for step in steps:
            try:
                parsed = self.gm.convert_expression_to_skill(step)
                if isinstance(parsed, tuple):
                    skill_name = str(parsed[0])
                    if skill_name not in available_skills:
                        invalid_steps.append(step)
                        continue
                elif isinstance(parsed, list):
                    # A list expression is only valid if each skill exists.
                    names = [str(x[0]) for x in parsed if isinstance(x, tuple) and len(x) > 0]
                    if not names or any(n not in available_skills for n in names):
                        invalid_steps.append(step)
                        continue
                else:
                    invalid_steps.append(step)
                    continue
                valid_steps.append(step)
            except Exception:
                invalid_steps.append(step)
        return valid_steps, invalid_steps

    def _append_invalid_steps_log(
        self,
        source: str,
        task: str,
        invalid_steps: list[str],
        raw_steps: list[str],
    ) -> None:
        path = self.invalid_step_log_path
        if not path:
            return
        try:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            rec = {
                "timestamp": dt.datetime.utcnow().isoformat() + "Z",
                "source": source,
                "task": task,
                "invalid_steps": list(invalid_steps),
                "raw_steps": list(raw_steps),
            }
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warn(f"Failed to append invalid step log: {e}")

    def _run_super_igor_action_planning(self, params: Dict[str, Any]) -> Dict[str, Any] | None:
        """
        Lightweight SuperIgor-style planner.
        Returns a dict compatible with planner.action_planning(...).res_dict:
        {
            "actions": ["move(x=1, y=0)", ...],
            "reasoning": "..."
        }
        """
        try:
            task = params.get("task_description", self.task_description)
            inventory = params.get("inventory", [])
            surroundings = params.get("surroundings", "")

            # Build compact skills dictionary from the currently retrieved skill library.
            skill_lines = []
            for item in self.skill_library:
                if not item:
                    continue
                expr = item.get("function_expression", "")
                desc = item.get("description", "")
                if expr:
                    skill_lines.append(f"- {expr}: {desc}")
            skills_dict = "\n".join(skill_lines[:30])

            prompt = f"""You control an agent in StarMojo, a 2D life-sim world inspired by Stardew Valley.
You must propose 1 or 2 key subtasks that best represent the instruction.

Output format:
- Return ONLY a Python list of strings.
- Each step must be a valid callable expression from SKILLS_DICT.

SKILLS_DICT:
{skills_dict}

Current inventory:
{inventory}

Current surroundings:
{surroundings}

Instruction:
{task}
"""

            messages = [{"role": "user", "content": prompt}]
            raw, _ = self.llm_provider.create_completion(messages=messages, max_tokens=256, temperature=0.2)
            actions = self._parse_super_igor_actions(raw)

            if not actions:
                return None

            return {
                "actions": actions[:config.number_of_execute_skills],
                "reasoning": "superIgor-style compact plan generation",
            }
        except Exception as e:
            logger.warn(f"SuperIgor planner failed, fallback to default planner: {e}")
            return None

    def _parse_super_igor_actions(self, raw: str) -> list[str]:
        if raw is None:
            return []
        text = raw.strip()
        # Handle fenced blocks.
        if "```" in text:
            text = text.replace("```python", "").replace("```", "").strip()
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass

        # Fallback: parse line by line
        lines = []
        for line in text.splitlines():
            line = line.strip().strip(",")
            if "(" in line and ")" in line:
                lines.append(line.strip('"').strip("'"))
        return lines

def exit_cleanup(runner):
    logger.write("Exiting pipeline.")
    runner.pipeline_shutdown()


