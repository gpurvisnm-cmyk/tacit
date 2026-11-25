Let P_T be the model parameters after T calls to train_step. For every Trainer configuration and every 0 <= t <= T, a run that takes t steps, calls save_checkpoint, calls load_checkpoint, and takes T - t more steps on the loaded trainer must end with

    P_T(interrupted at t) == P_T(uninterrupted)    (bitwise)

and step_count == T. This holds for all configurations and all t.
