import UI_Config as ui_config
from Core.Cubie import Cubie

class CubeController:
    def __init__(self, instance_data):
        self.instance = instance_data
        self.grid = {}
        # Mapping for rotation logic and identifying Centers
        self.face_map = {
            (1, 1, 0): 'FRONT', (1, 1, 2): 'BACK',
            (1, 2, 1): 'UP',    (1, 0, 1): 'DOWN',
            (0, 1, 1): 'LEFT',  (2, 1, 1): 'RIGHT'
        }
        self._initialize_cube()

    def _initialize_cube(self):
        """Creates 26 Cubies and identifies their connectivity."""
        for x in range(3):
            for y in range(3):
                for z in range(3):
                    if x == 1 and y == 1 and z == 1: continue
                    # Connectivity: 1 (Center), 2 (Edge), 3 (Corner)
                    conn = sum(1 for c in [x, y, z] if c != 1)
                    self.grid[(x, y, z)] = Cubie(x, y, z, conn, ui_config.TOTAL_EVAL_BUDGET)

    def get_algorithms_for_pos(self, pos):
        """
        DYNAMIC PIPELINE GENERATOR:
        1. Identify which face planes the coordinate belongs to.
        2. Retrieve [Algo, Priority] for those faces from UI_Config.
        3. Sort by Priority so the user chooses the 'Fire Order' (Tick 0, 1, 2).
        """
        x, y, z = pos
        touching_faces = []

        # Coordinate-to-Face Mapping
        if z == 0: touching_faces.append('FRONT')
        if z == 2: touching_faces.append('BACK')
        if y == 2: touching_faces.append('UP')
        if y == 0: touching_faces.append('DOWN')
        if x == 0: touching_faces.append('LEFT')
        if x == 2: touching_faces.append('RIGHT')

        # Gather face configurations from UI_Config
        face_configs = []
        for face in touching_faces:
            config = ui_config.FACE_SETTINGS.get(face)
            if config:
                face_configs.append(config)

        # SORT BY PRIORITY: Lowest priority number (e.g., 1) fires first (Tick 0)
        # This gives the user control over the pipeline sequence
        sorted_pipeline = sorted(face_configs, key=lambda f: f['priority'])

        # Return list of algorithm strings (e.g. ["GA", "SA"])
        return [f['algo'] for f in sorted_pipeline]

    def rotate_face(self, center_pos):
        """
        Moves Cubies to new coordinates. 
        Because get_algorithms_for_pos is called every tick, 
        pieces automatically inherit new pipelines after moving.
        """
        face_name = self.face_map.get(center_pos)
        if not face_name: return

        on_face = [pos for pos in self.grid if self._is_on_face(pos, face_name)]
        new_mappings = {}

        for pos in on_face:
            x, y, z = pos
            # 90-degree Coordinate Transformation
            if face_name in ['FRONT', 'BACK']:
                lx, ly = x - 1, y - 1
                nx, ny = (-ly + 1, lx + 1) if face_name == 'FRONT' else (ly + 1, -lx + 1)
                new_pos = (nx, ny, z)
            elif face_name in ['UP', 'DOWN']:
                lx, lz = x - 1, z - 1
                nx, nz = (-lz + 1, lx + 1) if face_name == 'UP' else (lz + 1, -lx + 1)
                new_pos = (nx, y, nz)
            elif face_name in ['LEFT', 'RIGHT']:
                ly, lz = y - 1, z - 1
                ny, nz = (-lz + 1, ly + 1) if face_name == 'LEFT' else (lz + 1, -ly + 1)
                new_pos = (x, ny, nz)

            cubie = self.grid[pos]
            cubie.pos = new_pos
            new_mappings[new_pos] = cubie

        # Atomic update of the grid keys
        for pos in on_face: del self.grid[pos]
        self.grid.update(new_mappings)
        print(f"Face {face_name} rotated. Pieces shifted to new Priority Zones.")

    def _is_on_face(self, p, face):
        checks = {
            'FRONT': p[2]==0, 'BACK': p[2]==2, 'UP': p[1]==2, 
            'DOWN': p[1]==0, 'LEFT': p[0]==0, 'RIGHT': p[0]==2
        }
        return checks.get(face, False)

    def run_macro_cycle(self):
        """Orchestrates the 3-tick sequence."""
        for tick in range(3):
            for cubie in self.grid.values():
                cubie.execute_tick(self, tick)
        
        # Check for stagnation-based rotation
        for pos, cubie in self.grid.items():
            if cubie.wrap_up_cycle() == "REQUEST_ROTATION":
                self.rotate_face(pos)
                break