#!/usr/bin/env python3
"""
this is a server for reset cmd vel 
"""
import rospy 
from rospy_tutorials.msg import HeaderString
from omegaconf import OmegaConf
def shudown():
    print ("data is recorded")

class DemonServer():
    def __init__(self, config:OmegaConf):
        self.total_epi = config.expert.min_episodes
        self.pub = rospy.Publisher('/episode_done', HeaderString, queue_size=1)
        self.is_epi_done = False 
        self.done_reason = None 

    def __call__(self, is_epi_done, done_reason):
        self.is_epi_done = is_epi_done
        self.done_reason = done_reason
    
    def pub_epi_info(self):
        if self.is_epi_done:
            message = f"Episode is Done, Reason:{self.done_reason}"
        else:
            message = f"Episode is not done"
        msg = HeaderString()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = 'expert_view'
        msg.data = message
        self.pub.publish(msg)

    def spin(self):
        rospy.spin()

    def close(self):
        rospy.on_shutdown(shudown)


