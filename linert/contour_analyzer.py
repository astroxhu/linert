"""Contour utilities for emitting-area and enclosed-mass estimates.

``ContourAnalyzer`` converts matplotlib contour paths into Shapely polygons,
removes nested duplicates, and provides point-in-polygon and mass integrals.
The helper :func:`prepare_polar_grid` maps a spherical density grid onto the
Cartesian image plane used by the radiative-transfer scripts.
"""

import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Polygon, Point
from shapely.strtree import STRtree
from matplotlib.colors import LogNorm


class ContourAnalyzer:
    def __init__(self, contour_set, show_results=False):
        """
        Initializes the analyzer by extracting, filtering, and indexing contour paths.
        
        :param contour_set: The QuadContourSet object from plt.contour().
        :param show_results: Boolean, if True, plots filtered vs original paths for verification.
        """
        # 1. Extract paths and convert to Shapely Polygons
        raw_polys = []
        for path in contour_set.get_paths():
            # Matplotlib paths can contain multiple sub-paths separated by MOVETO instructions.
            # We split them to avoid straight lines connecting unrelated segments.
            for sub_coords in path.to_polygons():
                if len(sub_coords) >= 3:
                    raw_polys.append(Polygon(sub_coords))
        
        # 2. Sort polygons by area (descending) to identify parent-child relationships
        raw_polys.sort(key=lambda x: x.area, reverse=True)
        
        # 3. Filter out redundant paths (polygons fully contained within a larger one)
        self.filtered_polys = []
        for poly in raw_polys:
            is_redundant = False
            for top_poly in self.filtered_polys:
                # Buffer(0) is a trick to fix minor topological invalidities
                if top_poly.contains(poly.buffer(0)):
                    is_redundant = True
                    break
            if not is_redundant:
                self.filtered_polys.append(poly)
        
        # 4. Build a Spatial Index (R-tree) for lightning-fast point-in-polygon queries
        self.tree = STRtree(self.filtered_polys)

        # 5. Optional Visual Verification
        if show_results:
            self._visualize_filtering(raw_polys)
    @property
    def total_area(self):
        """
        Returns the total surface area of all filtered contour regions.
        """
        return sum(poly.area for poly in self.filtered_polys)

    def _visualize_filtering(self, raw_polys):
        """
        Internal method to visualize the effect of path filtering.
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot All Original Paths
        ax1.set_title(f"Original Paths ({len(raw_polys)})")
        for poly in raw_polys:
            if poly.is_empty: continue
            x, y = poly.exterior.xy
            ax1.plot(x, y, color='blue', alpha=0.5, linewidth=1)
            ax1.fill(x, y, color='blue', alpha=0.1)
        
        # Plot Filtered Paths (Only Outer Boundaries)
        ax2.set_title(f"Filtered Paths ({len(self.filtered_polys)})")
        for poly in self.filtered_polys:
            x, y = poly.exterior.xy
            ax2.plot(x, y, color='red', linewidth=2)
            ax2.fill(x, y, color='red', alpha=0.2)
        
        for ax in [ax1, ax2]:
            ax.set_aspect('equal')
            ax.grid(True, linestyle='--', alpha=0.5)
            
        plt.tight_layout()
        plt.show()

    def contains_points(self, points_array):
        """
        Check if points are inside any of the filtered contour paths.
        :param points_array: Numpy array of shape (N, 2)
        :return: Boolean mask of shape (N,)
        """
        # Convert numpy array to a list of Shapely Point objects
        pts = [Point(p) for p in points_array]
        
        # Initialize result mask as all False
        mask = np.zeros(len(pts), dtype=bool)
        
        # Query the spatial tree to find candidate polygons for each point
        for i, pt in enumerate(pts):
            # The tree returns indices of polygons whose bounding boxes intersect the point
            possible_indices = self.tree.query(pt)
            for idx in possible_indices:
                if self.filtered_polys[idx].contains(pt):
                    mask[i] = True
                    break
        return mask

    def calculate_mass(self, r_faces, theta_faces, density_grid, debug=False):
        """
        Calculates the total mass within the contours using spherical volume integration.
        Mass = Sum(density * dV), where dV is calculated using face values of r and theta.
        
        :param r_faces: 1D array of r-face values (nx1 + 1)
        :param theta_faces: 1D array of theta-face values (nx2 + 1)
        :param density_grid: 2D array of shape (nx2, nx1) representing cell centers
        :param debug: If True, plots the mask overlay on density to verify alignment
        :return: float, total mass
        """
        # 1. Calculate cell centers for point-in-polygon check
        r_centers = 0.5 * (r_faces[:-1] + r_faces[1:])
        theta_centers = 0.5 * (theta_faces[:-1] + theta_faces[1:])
        
        # 2. Generate Cartesian points for the centers and check containment
        pts_cartesian = prepare_polar_grid(r_centers, theta_centers)
        mask_flat = self.contains_points(pts_cartesian)
        
        # 3. Reshape mask to match density_grid (nx2, nx1)
        mask_2d = mask_flat.reshape(len(theta_centers), len(r_centers))
        mask_2d = mask_2d[::-1] 
        if debug:
            self._debug_mass_mapping(theta_faces, r_faces, density_grid, mask_2d)
        
        # 4. Calculate volume of each cell using the provided formula
        # R_m (inner), R_p (outer)
        rm = r_faces[:-1]
        rp = r_faces[1:]
        
        # Theta_m (start), Theta_p (end)
        tm = theta_faces[:-1]
        tp = theta_faces[1:]
        
        # Phi values (assuming full rotation 0 to 2pi)
        phi_m, phi_p = 0.0, 2.0 * np.pi
        dphi = phi_p - phi_m
        
        # Component 1: 1/3 * (rp^3 - rm^3)
        vol_r = (1.0/3.0) * (rp**3 - rm**3)
        
        # Component 2: abs(cos(tm) - cos(tp))
        vol_theta = np.abs(np.cos(tm) - np.cos(tp))
        
        # Create 2D grid of volumes (dV) with shape (nx2, nx1)
        # Using meshgrid with indexing='ij' to match (theta, r) / (nx2, nx1)
        vol_theta_2d, vol_r_2d = np.meshgrid(vol_theta, vol_r, indexing='ij')
        #vol_r_2d, vol_theta_2d = np.meshgrid(vol_r, vol_theta)
        dV = vol_r_2d * vol_theta_2d * dphi
        print(f'total volume: {np.sum(dV[mask_2d]):.2e}')
        print(f'total density: {np.sum(density_grid[mask_2d]):.2e}')
        # 5. Integrate: Sum(density * dV) for masked cells
        total_mass = np.sum(density_grid[mask_2d] * dV[mask_2d])
        
        return total_mass

    def _debug_mass_mapping(self, theta, r, density, mask):
        """
        Visual verification to ensure mask_2d correctly aligns with density_grid.
        """
        #r_gridf,theta_gridf = np.meshgrid(r, theta)
        theta_gridf,r_gridf = np.meshgrid(theta,r,indexing='ij')
        x_gridf = r_gridf * np.sin(theta_gridf)
        y_gridf = r_gridf * np.cos(theta_gridf)

        plt.figure(figsize=(10, 4))
        
        plt.subplot(1, 2, 1)
        plt.title("Original Density Grid (Centers)")
        plt.pcolormesh(x_gridf, y_gridf, density, shading='auto',norm=LogNorm())
        plt.colorbar(label='Density')
        
        plt.subplot(1, 2, 2)
        plt.title("Mask Applied to Density")
        den0=np.zeros_like(density)
        masked_density = np.where(mask, density, 1e20)
        plt.pcolormesh(x_gridf, y_gridf, masked_density, shading='auto')
        plt.colorbar(label='Masked Density')
        
        plt.tight_layout()
        plt.show()

def prepare_polar_grid(r_array, theta_array):
    """
    Creates a Cartesian points array from a grid of r and theta values.
    :param r_array: 1D array of radii
    :param theta_array: 1D array of angles (radians)
    :return: 2D array of shape (len(r)*len(theta), 2)
    """
    #R, T = np.meshgrid(r_array, theta_array)
    T, R = np.meshgrid(theta_array, r_array, indexing='ij')
    X = R * np.cos(T)
    Y = R * np.sin(T)
    return np.column_stack((X.ravel(), Y.ravel()))
