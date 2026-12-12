"""P54. Experiment5 coordinates: x right, z forward, positive yaw clockwise."""
from dataclasses import dataclass, field
from math import sin, cos, atan2, hypot, pi


@dataclass
class Compass:
    x: float = 0.
    z: float = 0.
    yaw: float = 0.
    landmarks: dict = field(default_factory=dict)

    def advance(self, turn, distance):
        """Apply executed yaw in radians first, then signed travel in world units."""
        self.yaw = atan2(sin(self.yaw+turn), cos(self.yaw+turn))
        self.x += distance*sin(self.yaw)
        self.z += distance*cos(self.yaw)

    def observe(self, key, right, forward):
        s,c = sin(self.yaw),cos(self.yaw)
        self.landmarks[key] = (self.x+c*right+s*forward, self.z-s*right+c*forward)

    def read(self, key):
        x,z = self.landmarks[key]
        dx,dz = x-self.x,z-self.z
        s,c = sin(self.yaw),cos(self.yaw)
        right,forward = c*dx-s*dz,s*dx+c*dz
        dist = hypot(right,forward)
        angle = atan2(right,forward) if dist>1e-8 else None
        slot = 'here' if angle is None else ('ahead','right','behind','left')[
            int((angle*2/pi+.5)//1)%4]
        return dict(right=right,forward=forward,distance=dist,bearing=angle,slot=slot)


if __name__=='__main__':
    body=Compass()
    body.observe('painting',0,4)
    for _ in range(4):
        print(body.read('painting'))
        body.advance(pi/2,0)
