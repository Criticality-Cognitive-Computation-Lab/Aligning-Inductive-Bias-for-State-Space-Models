"""Check scientific protocol choices in the release launcher."""

import unittest

from scripts.reproduce import check_config, make_runs, parse_args


class ReproductionTests(unittest.TestCase):
    def runs(self, *argv):
        return make_runs(parse_args(list(argv)))

    def test_one_layer_protocol(self):
        runs = self.runs("--experiment", "one-layer")
        self.assertEqual(len(runs), 7)
        for run in runs:
            cfg = check_config(run)
            self.assertEqual(list(cfg.sweep.methods), ["standard_rnn", "baseline", "tdi"])
            self.assertEqual(list(cfg.sweep.seeds), [42, 123, 1024])
            self.assertEqual(cfg.trainer.epochs, 10 if cfg.dataloader.dataset in {"forda", "wafer"} else 15)
            self.assertTrue(cfg.dataloader.download)

    def test_low_data_frequency_loader_is_nonempty(self):
        runs = self.runs("--experiment", "deep", "--datasets", "freq_classification",
                         "--ratios", "0.00215", "--seeds", "0")
        self.assertEqual(len(runs), 3)
        for run in runs:
            cfg = check_config(run)
            self.assertEqual(cfg.loader.batch_size, 21)
            self.assertFalse(cfg.loader.drop_last)
            self.assertEqual(cfg.model.first_layer_n_ssm, "H")
            self.assertEqual(cfg.model.layer.n_ssm, 1)
        frozen = check_config(runs[2])
        self.assertTrue(frozen.model.spectral_bias.enabled)
        self.assertEqual(frozen.model.spectral_bias.mode, "hard")

    def test_all_layer_variant_capacity_and_scope(self):
        runs = self.runs("--experiment", "all-layer", "--datasets", "mnist",
                         "--ratios", "0.00464", "--seeds", "0")
        first, matched, all_layers = [check_config(run) for run in runs]
        self.assertEqual(first.model.first_layer_n_ssm, "H")
        self.assertEqual(first.model.layer.n_ssm, 1)
        self.assertIsNone(matched.model.layer.n_ssm)
        self.assertIsNone(all_layers.model.layer.n_ssm)
        self.assertEqual(matched.model.tdi_scope, "first_layer")
        self.assertEqual(all_layers.model.tdi_scope, "all_layers")

    def test_table_f10_frequency_batches(self):
        runs = self.runs("--experiment", "all-layer", "--variants", "first-all-h", "all",
                         "--datasets", "freq_classification", "--seeds", "0")
        self.assertEqual([check_config(run).loader.batch_size for run in runs],
                         [46, 46, 100, 100, 128, 128])

    def test_label_permutation_is_only_enabled_for_its_control(self):
        runs = self.runs("--experiment", "label-permutation", "--datasets", "mnist",
                         "--ratios", "0.02154", "--seeds", "42")
        configs = [check_config(run) for run in runs]
        self.assertEqual([cfg.model.task_spectrum.label_permutation.enabled for cfg in configs],
                         [False, False, True])
        self.assertEqual(configs[-1].model.task_spectrum.label_permutation.seed, 42)
        self.assertEqual(configs[-1].train.stage, "supervised")

    def test_extended_training_budgets(self):
        for dataset, epochs in [("mnist", 100), ("freq_classification", 50)]:
            runs = self.runs("--experiment", "extended", "--datasets", dataset, "--seeds", "0")
            self.assertTrue(all(check_config(run).trainer.max_epochs == epochs for run in runs))

    def test_offline_wandb_is_explicit_and_does_not_require_an_account(self):
        run = self.runs("--experiment", "deep", "--datasets", "mnist", "--ratios", "0.1",
                        "--seeds", "0", "--variants", "baseline", "--wandb-mode", "offline")[0]
        self.assertEqual(check_config(run).wandb.mode, "offline")

    def test_invalid_dataset_and_ratio_are_rejected(self):
        with self.assertRaises(ValueError):
            self.runs("--experiment", "extended", "--datasets", "cifar")
        with self.assertRaises(ValueError):
            self.runs("--experiment", "deep", "--ratios", "0")


if __name__ == "__main__":
    unittest.main()
