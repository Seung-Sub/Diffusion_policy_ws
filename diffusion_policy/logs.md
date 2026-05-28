(umi) kist@kist-MS-7E32:~/G1_Teleop_Datacollection$ python evaluate_dp.py --mode gr00t_rs_multi \
  --model-path checkpoints/g1_yellow_drink_unet_ep390_heldout0.01831.ckpt
[evaluate_dp] Running. UI must set Deploy=True to start policy loading.
[evaluate_dp] mode=gr00t_rs_multi action_method=tem slow=10.0Hz fast=60.0Hz device=cuda lag_compensate=True obs_ts_policy=min
00:14:27.720917 ERROR    [DeployDP] slow loop error: operands could not be broadcast worker_deploy_dp.py:768
                         together with shapes (32,1) (31,14)                                                
                         Traceback (most recent call last):                                                 
                           File                                                                             
                         "/home/kist/G1_Teleop_Datacollection/workers/worker_deploy_                        
                         dp.py", line 766, in _inference_loop                                               
                             self.do_slow()                                                                 
                           File                                                                             
                         "/home/kist/G1_Teleop_Datacollection/workers/worker_deploy_                        
                         dp.py", line 746, in do_slow                                                       
                             self.dp_inference(obs, obs_ts_ns)                                              
                           File                                                                             
                         "/home/kist/G1_Teleop_Datacollection/workers/worker_deploy_                        
                         dp.py", line 654, in dp_inference                                                  
                             hand_up[:ovl] = (1 - alpha) *                                                  
                         self._prev_hand_actions[self.primary_index:][:ovl] + alpha                         
                         * hand_up[:ovl]                                                                    
                         ValueError: operands could not be broadcast together with                          
                         shapes (32,1) (31,14)        
