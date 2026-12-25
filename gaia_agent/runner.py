"""
Runs a list of questions with many attempts at once, and can continue a run that stopped.

    Every question gets a "first" and a "second" attempt, by two different models.
    Same answer: the question is done.
    Different or missing: a stronger model makes a "tie_break" attempt.

Every attempt runs in its own process. There is one process pool of a single worker per slot, so
that a process that dies takes only its own attempt with it.
"""

import multiprocessing
import signal
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

from gaia_agent import config, live_view, shared_lock, spending, tools
from gaia_agent.run_log import RunLog, has_answer
from gaia_agent.scoring import is_same_answer


# =====================================================================
# Settings
# =====================================================================

FIRST_ATTEMPTS = ["first", "second"]  # these run at the same time, and do not see each other
TIE_BREAK = "tie_break"

# How often the parent looks up from waiting. Without this, Ctrl+C is not noticed on Windows.
WAIT_SECONDS = 0.5

# Errors that are not the agent's fault, so "resume" tries these attempts again
OUTSIDE_PROBLEMS = ("AttachmentDownloadError", "AgentGenerationError", "WorkerCrashedError")

# The settings of this process that every worker needs as well. A new process reads config.py
# again, so changes made while running (ie by the tests) would otherwise be lost.
WORKER_SETTING_NAMES = [
    "ATTACHMENTS_FOLDER", "TOOL_CACHE_FOLDER", "SPENDING_FILE", "OPENROUTER_LIMIT_USD",
    "GEMINI_LIMIT_USD", "MAX_STEPS_PER_ATTEMPT",
]


class Job:
    """One attempt that still has to run."""

    def __init__(self, question, attempt_name, earlier_answers=()):
        self.question = question
        self.attempt_name = attempt_name
        self.earlier_answers = list(earlier_answers)
        self.crash_count = 0

    @property
    def key(self):
        """Returns (task_id, attempt_name)."""
        return (self.question["task_id"], self.attempt_name)


def find_model(attempt_name):
    """Returns the model (str) that makes this attempt."""
    models_of_attempts = {
        "first": config.FIRST_MODEL,
        "second": config.SECOND_MODEL,
        TIE_BREAK: config.TIE_BREAK_MODEL,
    }

    return models_of_attempts[attempt_name]


# =====================================================================
# Inside a worker process
# =====================================================================

def set_up_worker(lock, use_tool_cache, settings):
    """Prepare a new worker process."""
    # Ctrl+C reaches every process. Only the parent reacts to it, and then stops the workers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    shared_lock.use_lock(lock)
    tools.USE_TOOL_CACHE = use_tool_cache
    for name, value in settings.items():
        setattr(config, name, value)


def make_error_result(question, attempt_name, error_text):
    """Returns a result (dict) for an attempt that crashed."""
    return {
        "task_id": question["task_id"],
        "attempt_name": attempt_name,
        "model": find_model(attempt_name),
        "status": "error",
        "final_answer": "",
        "raw_answer": "",
        "needed_final_request": False,
        "hit_step_limit": False,
        "steps_used": 0,
        "requests": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
        "seconds": 0.0,
        "error": error_text,
    }


def run_attempt(solve, question, attempt_name, earlier_answers, run_folder):
    """Run one attempt and save its result. A crash is recorded instead of raised.

    solve is the function that makes the attempt, or None for the real agent.

    Returns:
        The result (dict).
    """
    if solve is None:
        # Imported here, so that only a real run has to load the model libraries.
        from gaia_agent.agent import solve_attempt
        solve = solve_attempt

    run_log = RunLog.open(run_folder)
    model_id = find_model(attempt_name)
    run_log.write_event(
        "question",
        task_id=question["task_id"],
        attempt_name=attempt_name,
        model=model_id,
        question=question.get("question"),
        file_name=question.get("file_name"),
    )

    try:
        result = solve(question, attempt_name, model_id, run_log, earlier_answers)
    except Exception as error:
        error_text = f"{type(error).__name__}: {error}"
        result = make_error_result(question, attempt_name, error_text)

    # The worker saves the result itself, so that it survives even if the parent is stopped.
    run_log.write_result(result)

    return result


# =====================================================================
# Decisions
# =====================================================================

def needs_tie_break(first_result, second_result):
    """Returns True unless both attempts agree on an answer.

    Running out of steps does not matter when they agree: two different models that reach the
    same answer on their own are good evidence, and a tie-break is expensive.
    """
    if not has_answer(first_result) or not has_answer(second_result):
        return True

    return not is_same_answer(
        str(first_result["final_answer"]), str(second_result["final_answer"])
    )


def make_tie_break_job(question, results):
    """Look whether a question is ready for its tie-break.

    results is a dict of (task_id, attempt_name) -> result.

    Returns:
        The Job, or None when no tie-break is needed (yet).
    """
    task_id = question["task_id"]
    if (task_id, TIE_BREAK) in results:
        return None

    first_results = [results.get((task_id, name)) for name in FIRST_ATTEMPTS]
    if any(result is None or result["status"] == "quota" for result in first_results):
        return None
    if not needs_tie_break(*first_results):
        return None

    earlier_answers = [
        str(result["final_answer"]) for result in first_results if has_answer(result)
    ]

    return Job(question, TIE_BREAK, earlier_answers)


def find_finished_attempts(run_log):
    """Find the attempts that do not need to run again.

    An attempt that stopped on the quota is NOT finished. The same goes for one that failed for
    an outside reason, which says nothing about how well the agent solves the question.

    Returns:
        A dict of (task_id, attempt_name) -> result.
    """
    finished_attempts = {}
    for result in run_log.read_results():
        error_message = result.get("error") or ""
        has_outside_problem = error_message.startswith(OUTSIDE_PROBLEMS)
        key = (result["task_id"], result["attempt_name"])

        if result["status"] != "quota" and not has_outside_problem:
            finished_attempts[key] = result

    return finished_attempts


# =====================================================================
# The workers
# =====================================================================

def make_pool(context, lock):
    """Returns a process pool with ONE worker."""
    settings = {name: getattr(config, name) for name in WORKER_SETTING_NAMES}

    return ProcessPoolExecutor(
        max_workers=1,
        mp_context=context,
        initializer=set_up_worker,
        initargs=(lock, tools.USE_TOOL_CACHE, settings),
    )


def stop_workers(pools, processes_before):
    """Stop every worker that was started by this run.

    Waiting for them to leave by themselves can hang, when the agent's code is still running in
    one of them. We take the lock first, so that no worker is stopped while it writes a file.
    """
    with shared_lock.hold():
        workers = set(multiprocessing.active_children()) - processes_before
        for worker in workers:
            worker.terminate()
        for worker in workers:
            worker.join()

    for pool in pools:
        pool.shutdown(wait=True, cancel_futures=True)


# =====================================================================
# The run
# =====================================================================

class Run:
    """The state of one run: what waits, what runs and what is done."""

    def __init__(self, questions, run_log, solve, worker_count):
        self.run_log = run_log
        self.solve = solve
        self.context = multiprocessing.get_context("spawn")  # the only kind on Windows
        self.lock = self.context.RLock()
        self.pools = [None] * worker_count  # one per slot, made when the slot is first used
        self.idle_slots = list(range(worker_count))
        self.running = {}  # future -> (job, slot)
        self.waiting = deque()
        self.stop_status = None  # set when no new attempts may start
        self.questions = {question["task_id"]: question for question in questions}
        self.results = find_finished_attempts(run_log)

        for question in questions:
            for attempt_name in FIRST_ATTEMPTS:
                if (question["task_id"], attempt_name) not in self.results:
                    self.waiting.append(Job(question, attempt_name))
        for question in questions:
            self.add_tie_break(question)

    def add_tie_break(self, question):
        """Queue the tie-break of a question, if it needs one now."""
        job = make_tie_break_job(question, self.results)
        if job is None:
            return
        if any(waiting_job.key == job.key for waiting_job in self.waiting):
            return
        if any(running_job.key == job.key for running_job, _ in self.running.values()):
            return

        live_view.show_tie_break(job)
        self.waiting.appendleft(job)  # first in line, so that the question is finished soon

    def start_waiting_jobs(self):
        """Give waiting jobs to idle slots, unless a limit says stop."""
        while self.waiting and self.idle_slots and self.stop_status is None:
            if spending.is_run_limit_reached(self.run_log.run_id):
                self.stop_status = "stopped_run_cost"
                return

            job = self.waiting.popleft()
            slot = self.idle_slots.pop()
            if self.pools[slot] is None:
                self.pools[slot] = make_pool(self.context, self.lock)

            arguments = (run_attempt, self.solve, job.question, job.attempt_name,
                         job.earlier_answers, str(self.run_log.run_folder))
            try:
                future = self.pools[slot].submit(*arguments)
            except BrokenProcessPool:  # the worker died while it had nothing to do
                self.pools[slot] = make_pool(self.context, self.lock)
                future = self.pools[slot].submit(*arguments)

            live_view.show_start(job, find_model(job.attempt_name))
            self.running[future] = (job, slot)

    def collect(self, future):
        """Take the outcome of one finished future."""
        job, slot = self.running.pop(future)
        self.idle_slots.append(slot)

        try:
            result = future.result()
        except BrokenProcessPool:
            self.pools[slot].shutdown(wait=False)
            self.pools[slot] = None
            job.crash_count += 1
            if job.crash_count <= config.CRASH_RETRIES:
                live_view.show_crash(job)
                self.waiting.appendleft(job)
                return
            result = self.save_error(job, "WorkerCrashedError: the process of the attempt died")
        except Exception as error:
            result = self.save_error(job, f"WorkerCrashedError: {type(error).__name__}: {error}")

        self.results[job.key] = result
        live_view.show_end(result)

        if result["status"] == "quota":
            self.stop_status = "stopped_quota"
        self.add_tie_break(self.questions[job.question["task_id"]])

    def save_error(self, job, error_text):
        """Write the result of an attempt whose process could not do that itself.

        Returns:
            The result (dict).
        """
        result = make_error_result(job.question, job.attempt_name, error_text)
        self.run_log.write_result(result)

        return result

    def run_all(self):
        """Run until nothing is left to do, or no new attempts may start."""
        while True:
            self.start_waiting_jobs()
            if not self.running:
                return

            finished_futures, _ = wait(
                list(self.running), timeout=WAIT_SECONDS, return_when=FIRST_COMPLETED
            )
            for future in finished_futures:
                self.collect(future)


def run_questions(questions, run_log, solve=None, worker_count=None):
    """Run every attempt that is still needed, and finish the log.

    solve can be replaced by the tests. It must be a top-level function, because it is sent to
    the worker processes.

    Returns:
        The status of the run (str): "finished", "stopped_quota", "stopped_run_cost" or
        "interrupted". All but the first can be carried on with resume.
    """
    start_time = time.time()
    processes_before = set(multiprocessing.active_children())
    run = Run(questions, run_log, solve, worker_count or config.WORKERS)
    previous_lock = shared_lock.use_lock(run.lock)

    status = "finished"
    try:
        run.run_all()
        status = run.stop_status or "finished"
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        stop_workers([pool for pool in run.pools if pool is not None], processes_before)
        shared_lock.use_lock(previous_lock)

    run_log.finish(status, time.time() - start_time)
    live_view.show_status(status)

    return status
