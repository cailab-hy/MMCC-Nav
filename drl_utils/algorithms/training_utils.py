from typing import Callable

def critic_linear_schedule(
        initial_value: float = 2.5e-4, 
        threshold: float = 1.5e-5 , 
        ) -> Callable[[float], float]:
    """
    2.5e-4 -> 1.5e-5 : until 4_000_000
    """
    def func(progress_remaining: float) -> float:
        if progress_remaining * initial_value <= threshold:
            return threshold
        else: 
            return progress_remaining * initial_value 

    return func

def actor_linear_schedule(
                        initial_value: float = 0.0, 
                        threshold:float = 1.5e-5, 
                        ) -> Callable[[float], float]:
    """
    0.0 -> 1.5e-5:// 4000000
    """
    def func( threshold_remaining: float) -> float:

        return initial_value + (1-threshold_remaining) * threshold

    return func

