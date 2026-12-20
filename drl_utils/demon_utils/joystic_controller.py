#! /usr/bin/env python3

import sys
import signal
import rospy
from geometry_msgs.msg import TwistStamped
from rospy_tutorials.msg import HeaderString
from sensor_msgs.msg import Joy
import numpy as np
from collections import deque
from typing import Deque
import message_filters


def signalHandler(sig, frame):
    sys.exit(0)
signal.signal(signal.SIGINT, signalHandler)

class JoysticPlayer():
    def __init__(self):
        rospy.init_node('teleop')

        self.max_lin_vel = rospy.get_param('max_lin_vel')
        self.max_ang_vel = rospy.get_param('max_ang_vel')
        self.min_lin_vel = rospy.get_param('min_lin_vel')
        self.min_ang_vel = rospy.get_param('min_ang_vel')
        self.max_lin_acc = rospy.get_param('max_lin_acc')
        self.max_ang_acc = rospy.get_param('max_ang_acc')

        self.time_step = rospy.get_param('time_step_')
        # self.lin_control_sensitive = rospy.get_param('lin_control_sensitive')
        # self.ang_control_sensitive = rospy.get_param('ang_control_sensitive')

        self.joy_linear = 0.0
        self.joy_angle = 0.0
        self.linear_vel_seq = deque(maxlen=2)
        self.angular_vel_seq = deque(maxlen=2)
        self.linear_vel_seq.append(0.0)
        self.angular_vel_seq.append(0.0)
        sub1 = rospy.Subscriber('/joy_orig', Joy, self.cb_joy_msg)
        sub2 = rospy.Subscriber('/episode_done', HeaderString,self.cb_std_msg)
        self.pub = rospy.Publisher('/expert_cmd_vel', TwistStamped, queue_size=1)

    def cb_std_msg(self, std_msg: HeaderString):

        if std_msg.data.find('Done') != -1:
            self.angular_vel_seq.clear()
            self.linear_vel_seq.clear()
            self.linear_vel_seq.append(0.0)
            self.angular_vel_seq.append(0.0)

    def cb_joy_msg(self, twist_msg: Joy):
            
        def transform(
                      msg_method:Joy,
                      index: int, 
                      max_param: float, 
                      min_param: float, 
                      ) -> float:
            joy_control = np.clip(msg_method.axes[index], a_min = min_param, a_max = max_param)
            return joy_control

        self.joy_angle = transform(twist_msg, 3, self.max_ang_vel, self.min_ang_vel)
        self.joy_linear = transform(twist_msg, 1, self.max_lin_vel, self.min_lin_vel)
        self.angular_vel_seq.append(self.joy_angle)
        self.linear_vel_seq.append(self.joy_linear)

    def publish_joy(self):
        twistStam = TwistStamped()
        twistStam.header.stamp = rospy.Time.now()
        twistStam.header.frame_id = 'expert_view'
        twistStam.twist.linear.x = self.linear_vel_seq[-1] 
        twistStam.twist.angular.z = self.angular_vel_seq[-1]
        self.pub.publish(twistStam)

if __name__=="__main__":
    
    msg = """
    ---------------------------
    Moving around:
    left_joystic : linear
    right_joystic : angular

    
    CTRL-C to quit
    """

    joystic = JoysticPlayer()
    time_step = rospy.get_param('time_step_')
    print(msg)
    while not rospy.is_shutdown():
        try:
            joystic.publish_joy()
        except KeyboardInterrupt:
            print("exit program")
            break
        except Exception as e:
            print("%s"%e)
            
        finally:
            rospy.sleep(float(time_step))

