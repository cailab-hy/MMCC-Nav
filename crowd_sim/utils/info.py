class Timeout(object):
    def __init__(self):
        pass

    def __str__(self):
        return 'Timeout'
    

class ReachGoal(object):
    def __init__(self):
        pass

    def __str__(self):
        return 'Reaching goal'


class Discomfort(object):
    def __init__(self, min_dist):
        self.min_dist = min_dist

    def __str__(self):
        return 'Discomfort'


class Collision(object):
    def __init__(self):
        pass

    def __str__(self):
        return 'Collision'


class Nothing(object):
    def __init__(self):
        pass

    def __str__(self):
        return 'None'
    
class InValidAngular(object):

    def __init__(self):
        pass

    def __str__(self):
        return 'InValidAngular'
    

class InValidLinear(object):

    def __init__(self):
        pass

    def __str__(self):
        return 'InValidLinear'
    
class ResetCall(object):
    def __init__(self):
        pass

    def __str__(self):
        return 'Reset'

class CollisionOtherAgent(object):
    def __init__(self):
        pass

    def __str__(self):
        return 'Collision from other agent'
