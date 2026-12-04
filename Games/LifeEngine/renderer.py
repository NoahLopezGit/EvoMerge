"""Optional local Matplotlib view."""

from .organism import CellKind, footprint
from .world import World


class Renderer:
    def __init__(self, world: World):
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.colors import ListedColormap

        self.plt = plt
        self.grid = np.zeros((world.height, world.width), dtype=int)
        self.figure, self.axes = plt.subplots()
        self.image = self.axes.imshow(
            self.grid, interpolation="nearest", vmin=0, vmax=5,
            cmap=ListedColormap(["#f2f0e8", "#30343b", "#61a56a", "#3387a2", "#df7944", "#794fb0"]),
        )
        self.axes.set_xlabel("Green food · Blue mover · Orange mouth · Purple eye")
        plt.show(block=False)

    def draw(self, world: World) -> bool:
        if not self.plt.fignum_exists(self.figure.number):
            return False
        self.grid.fill(0)
        for x, y in world.walls:
            self.grid[y, x] = 1
        for x, y in world.food:
            self.grid[y, x] = 2
        colors = {CellKind.MOVER: 3, CellKind.MOUTH: 4, CellKind.EYE: 5}
        for organism in world.organisms.values():
            for kind, (x, y) in footprint(organism.anchor, organism.orientation).items():
                self.grid[y, x] = colors[kind]
        self.image.set_data(self.grid)
        self.axes.set_title(f"Life Engine | Tick {world.tick} | Population {len(world.organisms)}")
        self.figure.canvas.draw_idle()
        self.plt.pause(0.03)
        return True
