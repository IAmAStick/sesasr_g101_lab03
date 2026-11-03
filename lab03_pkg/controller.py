import math
import statistics

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry

import tf_transformations


class BumpGoController(Node):
 # Initialize the ROS 2 node with the name 'bump_go_controller'
    def __init__(self):
        super().__init__('bump_go_controller')

        # --------------------------------------------------
        # PARAMETERS
        # --------------------------------------------------
        self.declare_parameter('linear_speed', 0.12)                      #declare the parameters for the controller with default values
        self.declare_parameter('angular_speed', 1)
        self.declare_parameter('control_frequency', 10.0)
        self.declare_parameter('obstacle_threshold', 0.50)
        self.declare_parameter('clearance_hysteresis', 0.10)
        self.declare_parameter('front_angle', 20.0)
        self.declare_parameter('min_turn_time', 0.5)

        # Read the parameter values provided by the user,
        # or use the default values if no overrides are provided 
        self.linear_speed = float(
            self.get_parameter('linear_speed').value)
        self.angular_speed = float(
            self.get_parameter('angular_speed').value)
        self.control_frequency = float(
            self.get_parameter('control_frequency').value)
        self.obstacle_threshold = float(
            self.get_parameter('obstacle_threshold').value)
        self.clearance_hysteresis = float(
            self.get_parameter('clearance_hysteresis').value)
        self.front_angle = float(
            self.get_parameter('front_angle').value)
        self.min_turn_time = float(
            self.get_parameter('min_turn_time').value)

        # Enforce the TurtleBot3 Burger velocity limits
        # Linear velocity: maximum 0.22 m/s
        # Angular velocity: maximum 1.5 rad/s for this exercise           
        self.linear_speed = max(0.0, min(self.linear_speed, 0.22))
        self.angular_speed = max(0.0, min(self.angular_speed, 1.5))

        # Ensure that the control frequency is at least 1 Hz
        self.control_frequency = max(1.0, self.control_frequency)

        # --------------------------------------------------
        # ROBOT STATE
        # --------------------------------------------------
        # Store the most recently received sensor messages
        # None means that no message has been received yet
        self.scan_msg = None
        self.odom_msg = None

        # Controller states: GO or TURN
         # Initialize the finite-state controller
        # GO: move forward
        # TURN: rotate on the spot to avoid an obstacle
        self.state = 'GO'                                     #Robot starts in the GO state, moving forward
        self.turn_direction = 1.0                             #Direction of turn: 1.0 for left, -1.0 for right
        self.turn_elapsed = 0.0                               #Time elapsed since the start of the turn, used to ensure a minimum turn duration (Track the elapsed time since the current turn started)

        # --------------------------------------------------
        # ROS 2 INTERFACES
        # --------------------------------------------------
        # Create a publisher to send velocity commands to the robot
        # The Twist message contains linear and angular velocities
        self.cmd_pub = self.create_publisher(                  
            Twist, '/cmd_vel', 10)

        # Subscribe to the LiDAR topic /scan to receive obstacle distances
        from rclpy.qos import qos_profile_sensor_data 
        self.create_subscription(LaserScan, "scan", self.scan_callback, qos_profile_sensor_data)
            

         # Subscribe to the odometry topic /odom to receive the robot pose
        self.odom_sub = self.create_subscription(              
            Odometry, '/odom', self.odom_callback, 10)

        # Calculate the control-loop (timer) period from the desired frequency
        # For example, 10 Hz corresponds to a period of 0.1 seconds
        self.timer_period = 1.0 / self.control_frequency  

        # Execute the control_loop function periodically     
        self.timer = self.create_timer(                        
            self.timer_period, self.control_loop)

        # Print a message to indicate that the node has started
        self.get_logger().info(
            'Bump&Go controller started. Waiting for LiDAR data...')

    # ------------------------------------------------------
    # SENSOR CALLBACKS
    # ------------------------------------------------------
    def scan_callback(self, msg):
        # Store the latest LiDAR scan received from the /scan topic
        self.scan_msg = msg

    def odom_callback(self, msg):
        # Store the latest odometry message received from /odom
        self.odom_msg = msg

        # Extract the robot orientation, represented as a quaternion
        q = msg.pose.pose.orientation
        quaternion = [q.x, q.y, q.z, q.w]

        # Convert the quaternion into Euler angles: roll, pitch and yaw
        # Only yaw is needed to describe the robot heading on the 2D plane
        _, _, yaw = tf_transformations.euler_from_quaternion(           #La funzione restituisce roll, pitch e yaw. I primi due risultati vengono ignorati perché non servono al controller.
            quaternion)

        # Extract the robot position from the odometry message
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        # Store the pose components for monitoring and debugging
        # These values are not currently used by the control algorithm
        self.robot_x = x
        self.robot_y = y
        self.robot_yaw = yaw

    # ------------------------------------------------------
    # LIDAR PROCESSING
    # ------------------------------------------------------
    @staticmethod
    def normalize_angle(angle):
        # Normalize an angle to the interval [-pi, pi]
        # This avoids problems when comparing angles near +/- pi
        return math.atan2(math.sin(angle), math.cos(angle))

    def get_sector_ranges(self, center_angle, half_angle):
        """
        Return valid LiDAR distances inside an angular sector.
        Angles are expressed in radians, relative to the robot.
        """
        # If no scan has been received, return an empty list
        if self.scan_msg is None:
            return []

        # Access the latest LiDAR scan and initialize the result list
        scan = self.scan_msg
        sector = []

        # Iterate through all LiDAR measurements
        for i, raw_range in enumerate(scan.ranges):
            # Calculate the angle associated with the current measurement
            # using the first ray angle and the angular increment
            angle = scan.angle_min + i * scan.angle_increment

            # Ignore measurements outside the selected angular sector
            if abs(self.normalize_angle(
                    angle - center_angle)) > half_angle:
                continue

            # Ignore NaN measurements because they are not valid numbers
            if math.isnan(raw_range):
                continue

            # A positive infinite distance means that no obstacle was
            # detected within the sensor's maximum range
            # Represent it using the maximum LiDAR range
            if math.isinf(raw_range):
                if raw_range > 0:
                    sector.append(scan.range_max)
                continue
            # Ignore measurements below the sensor's minimum valid range
            if raw_range < scan.range_min:
                continue

            # Store the valid distance, capped at the maximum sensor range
            sector.append(min(raw_range, scan.range_max))

        # Return all valid distances belonging to the selected sector
        return sector

    def get_front_distance(self):
        """
        Conservative obstacle detection:
        minimum valid distance in the front sector.
        """
        # Convert the front sector half-angle from degrees to radians
        half_angle = math.radians(self.front_angle)

        # Select LiDAR measurements around the forward direction (0 radians)
        distances = self.get_sector_ranges(
            center_angle=0.0,
            half_angle=half_angle)

        # If no valid measurements are available, return infinity
        if not distances:
            return float('inf')

        # Use the minimum distance for conservative obstacle detection
        return min(distances)

    def get_side_clearance(self, side):
        """
        Estimate free space on the left or right.
        Uses the median to reduce sensitivity to noisy readings.
        """
        # Consider a sector extending 50 degrees on each side
        # of the selected lateral direction
        half_angle = math.radians(50.0)

        # The left direction is +90 degrees, the right direction is -90
        if side == 'left':
            center_angle = math.pi / 2.0
        else:
            center_angle = -math.pi / 2.0

        # Extract valid LiDAR measurements from the selected side sector
        distances = self.get_sector_ranges(
            center_angle=center_angle,
            half_angle=half_angle)
        
        # If no valid measurements are available, treat the side
        # as having zero estimated clearance
        if not distances:
            return 0.0

        # Return the median distance as an estimate of side clearance
        return statistics.median(distances)

    # ------------------------------------------------------
    # VELOCITY COMMANDS
    # ------------------------------------------------------
    def publish_velocity(self, linear, angular):
        # Create a Twist message to specify the robot velocity
        msg = Twist()

        # Set forward/backward linear velocity along the x-axis (m/s)
        msg.linear.x = float(linear)

        # Set rotational velocity around the z-axis (rad/s)
        # Positive values rotate left; negative values rotate right
        msg.angular.z = float(angular)

        # Publish the velocity command to the /cmd_vel topic
        self.cmd_pub.publish(msg)

    def stop_robot(self):
        # Stop both the linear and angular motion of the robot
        self.publish_velocity(0.0, 0.0)

    # ------------------------------------------------------
    # MAIN CONTROL LOOP
    # ------------------------------------------------------
    def control_loop(self):

        # Wait for the first LiDAR message before moving the robot
        if self.scan_msg is None:
            self.stop_robot()
            return

        # Calculate the minimum valid distance in the front sector
        front_distance = self.get_front_distance()

        # ==================== GO ====================
        if self.state == 'GO':

            # Check whether an obstacle is closer than the safety threshold
            if front_distance < self.obstacle_threshold:

                # Estimate the free space available on both sides
                left_clearance = self.get_side_clearance('left')
                right_clearance = self.get_side_clearance('right')

                # Choose the side with the larger estimated clearance
                if left_clearance >= right_clearance:
                    self.turn_direction = 1.0  # Turn left
                else:
                    self.turn_direction = -1.0  # Turn right

                # Switch to the TURN state and reset the turn timer
                self.state = 'TURN'
                self.turn_elapsed = 0.0

                # Log the obstacle detection and the selected direction
                self.get_logger().info(
                    f'Obstacle detected: {front_distance:.2f} m. '
                    f'Turning {"left" if self.turn_direction > 0 else "right"}.')

                # Stop forward motion before starting the rotation
                self.stop_robot()

            else:
                # If the path is clear, continue moving forward
                self.publish_velocity(self.linear_speed, 0.0)

        # ==================== TURN ====================
        elif self.state == 'TURN':

            # Update the elapsed turning time at each control iteration
            # This is an estimate based on the configured timer period
            self.turn_elapsed += self.timer_period

            # Calculate the distance required to consider the path clear
            # The hysteresis margin reduces repeated switching near the
            # obstacle detection threshold
            clear_threshold = (
                self.obstacle_threshold + self.clearance_hysteresis)

            # Resume forward motion only if:
            # 1. The front distance exceeds the clearance threshold
            # 2. The minimum turning time has elapsed
            if (front_distance > clear_threshold
                    and self.turn_elapsed >= self.min_turn_time):

                # Return to the GO state
                self.state = 'GO'

                # Log that the path is clear
                self.get_logger().info(
                    'Path clear. Moving forward again.')

                # Resume forward motion
                self.publish_velocity(self.linear_speed, 0.0)

            else:
                # Continue rotating on the spot in the selected direction
                # Linear velocity is zero and angular velocity is signed
                self.publish_velocity(
                    0.0,
                    self.turn_direction * self.angular_speed)

    # ------------------------------------------------------
    # CLEAN SHUTDOWN
    # ------------------------------------------------------
    def destroy_node(self):

        # Send a zero-velocity command before destroying the node
        self.stop_robot()

        # Call the parent class method to destroy the ROS 2 node
        super().destroy_node()


def main(args=None):

    # Initialize the ROS 2 communication system
    rclpy.init(args=args)

    # Create an instance of the Bump&Go controller
    controller = BumpGoController()

    try:
        # Keep the node running and process callbacks and timer events
        rclpy.spin(controller)

    except KeyboardInterrupt:
        # Allow the program to be interrupted with Ctrl+C
        pass

    finally:
        # Stop the robot, destroy the node and shut down ROS 2
        controller.stop_robot()
        controller.destroy_node()
        rclpy.shutdown()

# Execute main() only when this file is run directly
if __name__ == '__main__':
    main()
