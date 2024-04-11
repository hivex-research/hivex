from ray.rllib.algorithms.callbacks import DefaultCallbacks


class CustomMetricsCallback(DefaultCallbacks):
    def on_episode_end(self, worker, base_env, policies, episode, **kwargs):
        unity_env = base_env.get_sub_environments()[0]
        stats_side_channel = unity_env.stats_channel.stats

        for key, metric in stats_side_channel.items():
            episode.custom_metrics[key] = sum([value[0] for value in metric]) / len(
                metric
            )

        # add task count to metrics
        task_count = unity_env.task_count
        episode.custom_metrics["task_count"] = task_count
        print(f"adding task_count to metrics: {task_count}")

        # add total task count to metrics
        total_task_count = unity_env.total_task_count
        episode.custom_metrics["total_task_count"] = total_task_count
        print(f"adding total_task_count to metrics: {total_task_count}")
