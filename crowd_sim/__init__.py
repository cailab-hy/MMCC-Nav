import gymnasium.envs.registration as registration

registration.register(
    id='base_sim-v0',
    entry_point='crowd_sim.envs:BaseSim',
    kwargs = {
        'stack_scan_num': 4,
        'map_size': 100,
        'max_lin_vel': 0.6,
        'max_ang_vel': 0.6,
         }
)

registration.register(
    id='encoder_sim-v0',
    entry_point='crowd_sim.envs:EncoderSim',
    kwargs = {
        'train_phase': 'demon',
        'stack_scan_num': 4,
        'map_size': 100,
        'max_lin_vel': 0.6,
        'max_ang_vel': 0.6,
         }
)

registration.register(
    id='DataMap-v0',
    entry_point='crowd_sim.envs:DataMapSim',
    kwargs = {
        'train_phase': 'demon',
        'map_size': 100,
        'max_lin_vel': 0.6,
        'max_ang_vel': 0.6,
         }
)
registration.register(
    id='DataMapMlp-v0',
    entry_point='crowd_sim.envs:DataMapMlpSim',
    kwargs = {
        'train_phase': 'demon',
        'map_size': 100,
        'max_lin_vel': 0.6,
        'max_ang_vel': 0.6,
         }
)
registration.register(
    id='CollisionAvoidanceDataMap-v0',
    entry_point='crowd_sim.envs:CollisionAvoidanceDataMapSim',
    kwargs = {
        'phase': 'train',
        'map_size': 100,
        'num_channels': 5,
    }
)
registration.register(
    id='RLNav-v0',
    entry_point='crowd_sim.envs:RLNavSim',
    kwargs = {
        'phase': 'train',
        'map_size': 100,
        'num_channels': 5,
    }
)
registration.register(
    id='RLNavOrigin-v0',
    entry_point='crowd_sim.envs:RLNavOriginSim',
    kwargs = {
        'phase': 'train',
        'map_size': 100,
        'num_channels': 5,
    }
)

registration.register(
    id='DWA-v0',
    entry_point='crowd_sim.envs:DWASim',
    kwargs={
        'phase': 'train',
        'map_size': 100,
        'num_channels': 5,
    }
)
