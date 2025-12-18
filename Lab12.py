import math
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class BezierSurface:
    def __init__(self, control_points):
        self.control_points = control_points

    def bernstein(self, i, n, t):
        # Bernstein polynomial basis function
        return math.comb(n, i) * (t ** i) * ((1 - t) ** (n - i))

    def generate(self, u_steps=20, v_steps=20):
        n = len(self.control_points) - 1
        m = len(self.control_points[0]) - 1
        surface = []
        for u in np.linspace(0, 1, u_steps):
            row = []
            for v in np.linspace(0, 1, v_steps):
                x = y = z = 0
                for i in range(n + 1):
                    for j in range(m + 1):
                        B_i = self.bernstein(i, n, u)
                        B_j = self.bernstein(j, m, v)
                        point = self.control_points[i][j]
                        x += point[0] * B_i * B_j
                        y += point[1] * B_i * B_j
                        z += point[2] * B_i * B_j
                row.append((x, y, z))
            surface.append(row)
        return surface


class DooSabinSurface:
    def __init__(self, vertices, faces):
        self.original_vertices = vertices.copy()
        self.vertices = vertices
        self.faces = faces

    def calculate_face_point(self, face):
        x = sum(self.vertices[v][0] for v in face) / len(face)
        y = sum(self.vertices[v][1] for v in face) / len(face)
        z = sum(self.vertices[v][2] for v in face) / len(face)
        return (x, y, z)

    def subdivide(self, iterations=1):
        for _ in range(iterations):
            face_points = [self.calculate_face_point(face) for face in self.faces]
            edge_points = {}
            new_vertices = []

            for fi, face in enumerate(self.faces):
                for i in range(len(face)):
                    v1, v2 = face[i], face[(i + 1) % len(face)]
                    edge_key = tuple(sorted([v1, v2]))

                    if edge_key not in edge_points:
                        adj_faces = [fi]
                        for fj, f in enumerate(self.faces):
                            if fj != fi and v1 in f and v2 in f:
                                adj_faces.append(fj)

                        if len(adj_faces) == 2:
                            # Boundary edge case
                            ep_x = (self.vertices[v1][0] + self.vertices[v2][0] +
                                    face_points[adj_faces[0]][0] + face_points[adj_faces[1]][0]) / 4
                            ep_y = (self.vertices[v1][1] + self.vertices[v2][1] +
                                    face_points[adj_faces[0]][1] + face_points[adj_faces[1]][1]) / 4
                            ep_z = (self.vertices[v1][2] + self.vertices[v2][2] +
                                    face_points[adj_faces[0]][2] + face_points[adj_faces[1]][2]) / 4
                        else:
                            # Boundary edge case (if not exactly 2 adjacent faces)
                            ep_x = (self.vertices[v1][0] + self.vertices[v2][0] +
                                    face_points[fi][0]) / 3
                            ep_y = (self.vertices[v1][1] + self.vertices[v2][1] +
                                    face_points[fi][1]) / 3
                            ep_z = (self.vertices[v1][2] + self.vertices[v2][2] +
                                    face_points[fi][2]) / 3

                        edge_points[edge_key] = len(face_points) + len(new_vertices)
                        new_vertices.append((ep_x, ep_y, ep_z))

            vertex_points = []
            for vi, vertex in enumerate(self.vertices):
                adj_faces = [fi for fi, face in enumerate(self.faces) if vi in face]
                if adj_faces:
                    vp_x = sum(face_points[fi][0] for fi in adj_faces) / len(adj_faces)
                    vp_y = sum(face_points[fi][1] for fi in adj_faces) / len(adj_faces)
                    vp_z = sum(face_points[fi][2] for fi in adj_faces) / len(adj_faces)
                    vertex_points.append((vp_x, vp_y, vp_z))
                else:
                    vertex_points.append(vertex)

            all_vertices = face_points + new_vertices + vertex_points
            new_faces = []
            face_offset = 0
            edge_offset = len(face_points)
            vertex_offset = len(face_points) + len(new_vertices)

            for fi, face in enumerate(self.faces):
                for i in range(len(face)):
                    v1, v2 = face[i], face[(i + 1) % len(face)]
                    edge_key = tuple(sorted([v1, v2]))
                    new_face = [face_offset + fi, edge_offset + edge_points[edge_key],
                                vertex_offset + v2, vertex_offset + v1]
                    new_faces.append(new_face)

            self.vertices = all_vertices
            self.faces = new_faces
        return self.vertices, self.faces


def create_bezier_surface():
    print("\n" + "=" * 50)
    print("CREATING BEZIER SURFACE")
    print("=" * 50)

    n = int(input("Enter number of control point rows (min 2): "))
    m = int(input("Enter number of control point columns (min 2): "))

    points = []
    print(f"\nEnter coordinates for {n}x{m} control points (format: x y z):")

    for i in range(n):
        row = []
        print(f"\n--- Row {i + 1} ---")
        for j in range(m):
            while True:
                try:
                    coords = input(f"Point ({i + 1},{j + 1}): ").strip().split()
                    if len(coords) != 3:
                        print("Error: 3 numbers separated by spaces are required")
                        continue
                    x, y, z = map(float, coords)
                    row.append((x, y, z))
                    break
                except ValueError:
                    print("Error: Please enter numbers")
        points.append(row)

    return BezierSurface(points)


def create_doosabin_surface():
    print("\n" + "=" * 50)
    print("CREATING DOO-SABIN SURFACE")
    print("=" * 50)

    v_count = int(input("Enter number of vertices (min 3): "))

    vertices = []
    print(f"\nEnter coordinates for {v_count} vertices (format: x y z):")
    for i in range(v_count):
        while True:
            try:
                coords = input(f"Vertex {i + 1}: ").strip().split()
                if len(coords) != 3:
                    print("Error: 3 numbers separated by spaces are required")
                    continue
                x, y, z = map(float, coords)
                vertices.append((x, y, z))
                break
            except ValueError:
                print("Error: Please enter numbers")

    f_count = int(input(f"\nEnter number of faces: "))
    faces = []
    print("\nEnter vertex indices for each face (indices start from 0):")
    print("Triangle example: 0 1 2")
    print("Quad example: 0 1 2 3")

    for i in range(f_count):
        while True:
            try:
                indices = list(map(int, input(f"Face {i + 1}: ").split()))
                if len(indices) < 3:
                    print("Error: minimum 3 vertices")
                    continue
                if any(idx < 0 or idx >= v_count for idx in indices):
                    print(f"Error: indices must be from 0 to {v_count - 1}")
                    continue
                faces.append(indices)
                break
            except ValueError:
                print("Error: Enter integers separated by spaces")

    return DooSabinSurface(vertices, faces)


def visualize_bezier_with_controls():
    bezier = create_bezier_surface()

    print("\n" + "=" * 50)
    print("VISUALIZING BEZIER SURFACE")
    print("=" * 50)

    subdivision = int(input("Enter subdivision level (0-3): "))
    if subdivision < 0 or subdivision > 3:
        subdivision = 0

    u_steps = 10 * (2 ** subdivision)
    v_steps = 10 * (2 ** subdivision)
    surface = bezier.generate(u_steps, v_steps)
    
    # Trigger image generation for visualization
    

    fig = plt.figure(figsize=(12, 10))

    ax = fig.add_subplot(111, projection='3d')
    X = np.array([[p[0] for p in row] for row in surface])
    Y = np.array([[p[1] for p in row] for row in surface])
    Z = np.array([[p[2] for p in row] for row in surface])

    ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)

    flat_points = [p for row in bezier.control_points for p in row]
    cx = [p[0] for p in flat_points]
    cy = [p[1] for p in flat_points]
    cz = [p[2] for p in flat_points]
    ax.scatter(cx, cy, cz, c='red', s=80, label='Control Points', edgecolors='black')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(
        f'Bezier Surface\nGrid Size: {len(bezier.control_points)}x{len(bezier.control_points[0])}\nSubdivision: {subdivision} ({u_steps}x{v_steps} points)')
    ax.legend()

    plt.tight_layout()
    plt.show()


def visualize_doosabin_with_controls():
    doosabin = create_doosabin_surface()

    print("\n" + "=" * 50)
    print("VISUALIZING DOO-SABIN SURFACE")
    print("=" * 50)

    iterations = int(input("Enter number of subdivision iterations (1-3): "))
    if iterations < 1 or iterations > 3:
        iterations = 1

    original_vertices, original_faces = doosabin.original_vertices, doosabin.faces

    doosabin.subdivide(iterations)

    # Trigger image generation for visualization
    

    fig, axes = plt.subplots(1, 2, figsize=(15, 7), subplot_kw={'projection': '3d'})

    axes[0].set_title('Original Mesh')
    for face in original_faces:
        if len(face) >= 3:
            face_verts = [original_vertices[i] for i in face]
            x = [v[0] for v in face_verts] + [face_verts[0][0]]
            y = [v[1] for v in face_verts] + [face_verts[0][1]]
            z = [v[2] for v in face_verts] + [face_verts[0][2]]
            axes[0].plot(x, y, z, 'b-', alpha=0.7)

    vx_orig = [v[0] for v in original_vertices]
    vy_orig = [v[1] for v in original_vertices]
    vz_orig = [v[2] for v in original_vertices]
    axes[0].scatter(vx_orig, vy_orig, vz_orig, c='red', s=60, label=f'Original Vertices ({len(original_vertices)})')
    axes[0].set_xlabel('X')
    axes[0].set_ylabel('Y')
    axes[0].set_zlabel('Z')
    axes[0].legend()

    axes[1].set_title(f'After {iterations} Subdivision Iterations')
    for face in doosabin.faces:
        if len(face) >= 3:
            face_verts = [doosabin.vertices[i] for i in face]
            x = [v[0] for v in face_verts] + [face_verts[0][0]]
            y = [v[1] for v in face_verts] + [face_verts[0][1]]
            z = [v[2] for v in face_verts] + [face_verts[0][2]]
            axes[1].plot(x, y, z, 'b-', alpha=0.7)

    vx_ref = [v[0] for v in doosabin.vertices]
    vy_ref = [v[1] for v in doosabin.vertices]
    vz_ref = [v[2] for v in doosabin.vertices]
    axes[1].scatter(vx_ref, vy_ref, vz_ref, c='green', s=40, label=f'Refined Vertices ({len(doosabin.vertices)})')
    axes[1].set_xlabel('X')
    axes[1].set_ylabel('Y')
    axes[1].set_zlabel('Z')
    axes[1].legend()

    plt.suptitle(
        f'Doo-Sabin Surface\n{len(original_vertices)} Original Vertices, {iterations} Subdivision Iterations')
    plt.tight_layout()
    plt.show()


def show_examples():
    print("\n" + "=" * 50)
    print("EXAMPLES")
    print("=" * 50)

    print("1. Bezier surface example with different subdivision levels")
    print("2. Doo-Sabin surface example with different iterations")
    choice = input("\nSelect an example: ")

    if choice == '1':
        points = [
            [(-2, -2, 0), (-0.5, -2, 2), (0.5, -2, 1), (2, -2, 0)],
            [(-2, -0.5, 1), (-0.5, -0.5, 3), (0.5, -0.5, 2), (2, -0.5, 1)],
            [(-2, 0.5, 0), (-0.5, 0.5, 2), (0.5, 0.5, 3), (2, 0.5, 1)],
            [(-2, 2, 0), (-0.5, 2, 1), (0.5, 2, 2), (2, 2, 0)]
        ]

        bezier = BezierSurface(points)
        
        # Trigger image generation for visualization
        

        fig, axes = plt.subplots(1, 3, figsize=(18, 6), subplot_kw={'projection': '3d'})

        for idx, subdivision in enumerate([0, 1, 2]):
            ax = axes[idx]
            u_steps = 10 * (2 ** subdivision)
            v_steps = 10 * (2 ** subdivision)
            surface = bezier.generate(u_steps, v_steps)

            X = np.array([[p[0] for p in row] for row in surface])
            Y = np.array([[p[1] for p in row] for row in surface])
            Z = np.array([[p[2] for p in row] for row in surface])

            ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)

            flat_points = [p for row in points for p in row]
            cx = [p[0] for p in flat_points]
            cy = [p[1] for p in flat_points]
            cz = [p[2] for p in flat_points]
            ax.scatter(cx, cy, cz, c='red', s=50, label='Control Points')

            ax.set_title(f'Subdivision: {subdivision} ({u_steps}x{v_steps} points)')
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')

        plt.suptitle('Bezier Surface Example with Different Subdivision Levels')
        plt.tight_layout()
        plt.show()

    elif choice == '2':
        vertices = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                    (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
        faces = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
                 [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
        
        # Trigger image generation for visualization
        

        fig, axes = plt.subplots(2, 2, figsize=(14, 12), subplot_kw={'projection': '3d'})
        axes = axes.flatten()

        for idx, iterations in enumerate([0, 1, 2, 3]):
            ax = axes[idx]
            # Use fresh data for each iteration plot
            doosabin = DooSabinSurface(vertices[:], faces[:])

            if iterations > 0:
                doosabin.subdivide(iterations)

            for face in doosabin.faces:
                if len(face) >= 3:
                    face_verts = [doosabin.vertices[i] for i in face]
                    x = [v[0] for v in face_verts] + [face_verts[0][0]]
                    y = [v[1] for v in face_verts] + [face_verts[0][1]]
                    z = [v[2] for v in face_verts] + [face_verts[0][2]]
                    ax.plot(x, y, z, 'b-', alpha=0.7)

            if iterations == 0:
                vx = [v[0] for v in doosabin.original_vertices]
                vy = [v[1] for v in doosabin.original_vertices]
                vz = [v[2] for v in doosabin.original_vertices]
                color, label = 'red', 'Original Vertices'
                size = 60
            else:
                vx = [v[0] for v in doosabin.vertices]
                vy = [v[1] for v in doosabin.vertices]
                vz = [v[2] for v in doosabin.vertices]
                color, label = 'green', 'Refined Vertices'
                size = 30

            ax.scatter(vx, vy, vz, c=color, s=size, label=f'{label} ({len(doosabin.vertices)})')
            ax.set_title(f'Iteration: {iterations}')
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')

        plt.suptitle('Doo-Sabin Surface Example with Different Subdivision Iterations')
        plt.tight_layout()
        plt.show()
        
    else:
        print("Invalid choice.")


def main():
    print("=" * 60)
    print("LAB WORK: SURFACE CONSTRUCTION ALGORITHMS")
    print("=" * 60)

    while True:
        print("\nMAIN MENU:")
        print("1. Build Bezier Surface (Custom Data)")
        print("2. Build Doo-Sabin Surface (Custom Data)")
        print("3. Show Examples")
        print("0. Exit")

        choice = input("\nSelect action: ")

        if choice == '1':
            visualize_bezier_with_controls()
        elif choice == '2':
            visualize_doosabin_with_controls()
        elif choice == '3':
            show_examples()
        elif choice == '0':
            print("\nExiting program.")
            break
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
