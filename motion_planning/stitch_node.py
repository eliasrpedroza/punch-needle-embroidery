


class Stitch(Node):
    """Perform stitching node."""

    def __init__(self):
        super().__init__('stitch_node')

        # Subscribers --------------------------------------
        pattern

        # TF -----------------------------------------------
        fabric_frame

        # Actions ------------------------------------------
        Move_robot

        # Services -----------------------------------------

        fabric_calibration

        initial_stitch
        
        stitch_pattern

        return_to_start

        # Parameters ---------------------------------------

        self.declare_parameter('needle_offset', 0.5)
        self.needle_offset = self.get_parameter('needle_offset').value

        self.declare_parameter('fabric_height_offset', [0.2, 0.2, 0.5])
        self.fabric_offset = self.get_parameter('fabric_height_offset').value

        self.declare_parameter('stitch_depth', 0.3)
        self.stitch_depth = self.get_parameter('stitch_deoth').value

        self.pattern_traj = []
        self.fabric_z = 0.0
        self.starting_pos = [0.0, 0.0]

        # CB -----------------------------------------------

        def pattern_cb(self, msg):
            self.pattern_traj = msg

        FABRIC_FRAME_TF function


        async def fabric_calibration_cb(self, request, response): # MIGHT NOT NEED
            """
            Steps:
              1. Read fabric_frame position
              2. Robot moves to XY pos of fabric_frame + fabric_offset
              3. Robot moves down to fabric z = fabric_frame[2] + fabric_offset[2] - needle_offset
              4. Some way to verify that is correct and save in self.fabric_z
            """
            pass

        async def initial_stitch_cb(self, request, response):
            """
            Steps
              1. Robot moves to starting pos
              2. Robot moves down slowly to fabric_z
              3. Robot moves down stitch depth
              4. Robot stops
            """
            pass

        async def return_to_start_cb(self, request, response):
            """
            Steps
              1. Robot moves up to fabric_z + tolerance
              2. Robot moves back down tolerance/2
              3. Robot Orients needle to self.pattern_traj[2]
              4. Robot moves to xy of self.pattern_traj[0,1]
              5. Robot pushes down stitch_depth
              5. Repeat until pattern finished
            """
            pass

        async def return_to_start_cb(self, request, response):
            pass
