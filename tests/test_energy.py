import unittest
from unittest.mock import patch

import numpy as np

from boltzmann_lab.core.config import BARRIER_RESPONSE, DT, POTENTIAL_POINTS, WORLD_W
from boltzmann_lab.core.simulation import BoltzmannSimulation


class EnergyTests(unittest.TestCase):
    def make_gas(self, potential=None):
        sim = BoltzmannSimulation()
        sim.rng = np.random.default_rng(2026)
        sim.temperature = 0.3
        if potential is None:
            x = np.linspace(0, 1, POTENTIAL_POINTS)
            potential = 4 * (x - 0.5) ** 2
        sim.set_potential(potential)
        sim.reset_particles()
        return sim

    def test_single_particle_has_the_selected_temperature(self):
        sim = self.make_gas(np.zeros(POTENTIAL_POINTS))
        sim.n = 1
        for temperature in (0.0, 1.0):
            with self.subTest(temperature=temperature):
                sim.temperature = temperature
                sim.reset_particles()
                before = sim.positions.copy()
                self.assertAlmostEqual(sim.effective_temperature(), temperature)
                sim.step(DT)
                self.assertEqual(np.array_equal(sim.positions, before), temperature == 0.0)

    def test_long_run_has_no_secular_energy_drift_but_temperature_fluctuates(self):
        sim = self.make_gas()
        initial = sim.mechanical_energy()
        energies, temperatures = [], []
        for i in range(30000):
            sim.step(DT)
            if i % 300 == 0:
                energies.append(sim.mechanical_energy())
                temperatures.append(sim.effective_temperature())
        self.assertLess(max(abs(e - initial) for e in energies) / initial, 1e-8)
        self.assertGreater(np.std(temperatures), 0.002)

    def test_nonflat_potentials_and_demon_remain_stable(self):
        x = np.linspace(0, 1, POTENTIAL_POINTS)
        for potential in (0.5 + 0.5 * np.cos(4 * np.pi * x), np.exp(-((x - 0.5) / 0.13) ** 2)):
            sim = self.make_gas(potential)
            sim.barrier_mode = 5
            sim.demon_rule_mode = "speed"
            sim.demon_assign_sides()
            initial = sim.mechanical_energy()
            for _ in range(5000):
                sim.step(DT)
            self.assertAlmostEqual(sim.mechanical_energy() / initial, 1.0, places=8)
            self.assertEqual(sim.demon_queue, [])

    def moving_wall_gas(self):
        sim = self.make_gas(np.zeros(POTENTIAL_POINTS))
        sim.n = 1
        sim.barrier_mode = 1
        sim.positions = np.array([[sim.barrier_x - sim.radius - 0.001, 0.5]])
        sim.velocities = np.array([[1.0, 0.0]])
        sim.barrier_goal = 0.4999
        return sim

    def test_physical_work_of_moving_wall_is_preserved(self):
        sim = self.moving_wall_gas()
        sim.step(DT)
        expected_velocity = 2 * sim.barrier_velocity - 1.0
        self.assertLess(expected_velocity, -1)
        self.assertAlmostEqual(sim.velocities[0, 0], expected_velocity)
        self.assertAlmostEqual(sim.mechanical_energy(), 0.5 * expected_velocity ** 2)
        self.assertGreater(sim.mechanical_energy(), 0.5)

    def test_wall_without_work_does_not_heat_the_gas(self):
        sim = self.moving_wall_gas()
        sim.barrier_does_work = False
        sim.step(DT)
        self.assertAlmostEqual(sim.mechanical_energy(), 0.5)

    def test_moving_wall_keeps_the_flight_after_contact(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                sim = self.moving_wall_gas()
                wall_speed = -side * 0.3
                initial_x = sim.barrier_x + side * (sim.radius + 0.001)
                initial_v = -side * 1.0
                sim.positions[0, 0] = initial_x
                sim.velocities[0] = [initial_v, 0.2]
                sim.barrier_goal = sim.barrier_fraction + wall_speed / (WORLD_W * BARRIER_RESPONSE)
                contact_time = 0.001 / 0.7
                outgoing = 2.0 * wall_speed - initial_v
                expected_x = (sim.barrier_x + wall_speed * contact_time + side * sim.radius
                              + outgoing * (DT - contact_time))
                sim.step(DT)
                self.assertAlmostEqual(sim.positions[0, 0], expected_x)
                self.assertAlmostEqual(sim.velocities[0, 0], outgoing)
                self.assertAlmostEqual(sim.velocities[0, 1], 0.2)

    def test_moving_wall_cooling_preserves_tangential_motion_in_a_force_field(self):
        for accelerated in (True, False):
            for side in (-1, 1):
                with self.subTest(accelerated=accelerated, side=side):
                    sim = self.moving_wall_gas()
                    potential = np.linspace(0, 1, POTENTIAL_POINTS)
                    sim.set_potential(potential if side == -1 else potential[::-1])
                    wall_speed = -side * 0.5
                    sim.positions[0, 0] = sim.barrier_x + side * (sim.radius + 0.0001)
                    sim.velocities[0] = [-side * 1.0, 0.01]
                    sim.barrier_goal = sim.barrier_fraction + wall_speed / (WORLD_W * BARRIER_RESPONSE)
                    force = sim.force_x(sim.positions[:, 0])[0]
                    relative = -0.5
                    contact_time = 0.0002 / (-relative + np.sqrt(relative**2 - 2 * side * force * 0.0001))
                    incoming = -side + force * contact_time
                    outgoing = 2 * wall_speed - incoming
                    expected_v = outgoing + force * (DT - contact_time)
                    initial_energy = sim.mechanical_energy()
                    expected_work = 2 * wall_speed * (wall_speed - incoming)
                    with patch('boltzmann_lab.core.simulation.NUMBA_OK', accelerated):
                        sim.step(DT)
                    self.assertAlmostEqual(sim.velocities[0, 0], expected_v, places=10)
                    self.assertAlmostEqual(sim.velocities[0, 1], 0.01, places=10)
                    self.assertAlmostEqual(sim.mechanical_energy(), initial_energy + expected_work, places=10)

    def test_moving_wall_catches_a_stationary_particle_without_losing_its_side(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                sim = self.moving_wall_gas()
                sim.positions[0, 0] = sim.barrier_x + side * (sim.radius + 0.001)
                sim.velocities[0] = [0.0, 0.1]
                sim.barrier_goal = 0.1 if side == -1 else 0.9
                sim.step(DT)
                self.assertGreater(side * (sim.positions[0, 0] - sim.barrier_x), sim.radius)
                self.assertAlmostEqual(sim.velocities[0, 0], 2 * sim.barrier_velocity)
                self.assertAlmostEqual(sim.velocities[0, 1], 0.1)

    def test_moving_circles_transfer_work_without_slowing_remote_particles(self):
        for accelerated in (True, False):
            for direction in (-1, 1):
                for does_work in (True, False):
                    with self.subTest(accelerated=accelerated, direction=direction, does_work=does_work):
                        sim = BoltzmannSimulation()
                        sim.n = 2
                        sim.barrier_mode = 3
                        sim.scatter_count = 1
                        sim.barrier_does_work = does_work
                        sim.set_potential([0, 0])
                        circle = sim.obstacles()[0]
                        sim.positions = np.array([
                            [sim.barrier_x + direction * (circle.a + sim.radius + 0.001), circle.cy],
                            [0.3, 0.2],
                        ])
                        sim.velocities = np.array([[-direction * 0.2, 0.0], [0.2, 0.1]])
                        remote_position = sim.positions[1].copy()
                        sim.barrier_goal = 0.9 if direction == 1 else 0.1
                        with patch('boltzmann_lab.core.simulation.NUMBA_OK', accelerated):
                            sim.step(DT)
                            wall_speed = sim.barrier_velocity if does_work else 0.0
                            reflected_speed = 2 * wall_speed + direction * 0.2
                            np.testing.assert_allclose(sim.velocities[0], [reflected_speed, 0.0], atol=1e-9)
                            np.testing.assert_allclose(sim.velocities[1], [0.2, 0.1], atol=1e-10)
                            expected_energy = 0.5 * (reflected_speed**2 + 0.2**2 + 0.1**2)
                            self.assertAlmostEqual(sim.mechanical_energy(), expected_energy, places=8)

                            # Continue dragging, then release; the remote particle
                            # must continue its free flight throughout both phases.
                            for _ in range(9):
                                sim.step(DT)
                            sim.barrier_goal = sim.barrier_fraction
                            for _ in range(10):
                                sim.step(DT)
                            np.testing.assert_allclose(sim.velocities[1], [0.2, 0.1], atol=1e-10)
                            np.testing.assert_allclose(sim.positions[1], remote_position + 20 * DT * np.array([0.2, 0.1]),
                                                       atol=1e-10)
                            self.assertAlmostEqual(sim.mechanical_energy(), expected_energy, places=8)

    def test_parameter_changes_define_a_new_energy_without_resetting_temperature(self):
        sim = self.make_gas()
        sim.energy_scale = 2.0
        target = sim.mechanical_energy()
        for _ in range(1000):
            sim.step(DT)
        self.assertAlmostEqual(sim.mechanical_energy(), target, places=8)

    def test_zero_velocities_remain_finite(self):
        sim = self.make_gas(np.zeros(POTENTIAL_POINTS))
        sim.velocities[:] = 0
        for _ in range(10):
            sim.step(DT)
        self.assertTrue(np.isfinite(sim.velocities).all())
        self.assertEqual(sim.kinetic_energy(), 0)


if __name__ == "__main__":
    unittest.main()
