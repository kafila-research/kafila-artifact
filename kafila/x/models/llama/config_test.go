package llama

import "testing"

// Mistral 3 nests its text model under text_config beside a vision tower,
// keeps rope_theta inside rope_parameters, and may state head_dim: each has
// to be read, or the model rotates and reshapes as some other model.
func TestMistral3ConfigIsReadFromWhereItKeepsIt(t *testing.T) {
	cfg, err := parseConfig([]byte(`{
		"architectures": ["Mistral3ForConditionalGeneration"],
		"tie_word_embeddings": true,
		"text_config": {
			"hidden_size": 3072, "num_hidden_layers": 26, "num_attention_heads": 32, "num_key_value_heads": 8,
			"head_dim": 128, "intermediate_size": 9216, "vocab_size": 131072, "rms_norm_eps": 1e-5,
			"rope_parameters": {"rope_type": "yarn", "rope_theta": 1000000.0, "factor": 16.0,
				"original_max_position_embeddings": 16384, "beta_fast": 32.0, "beta_slow": 1.0,
				"mscale": 1.0, "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.1}
		},
		"vision_config": {"hidden_size": 1024}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.HiddenSize != 3072 || cfg.NumHiddenLayers != 26 || cfg.HeadDimConfig != 128 {
		t.Errorf("text config not read: hidden %d layers %d head_dim %d", cfg.HiddenSize, cfg.NumHiddenLayers, cfg.HeadDimConfig)
	}
	if cfg.RopeTheta != 1e6 {
		t.Errorf("rope_theta %v, want the 1e6 rope_parameters holds", cfg.RopeTheta)
	}
	if !cfg.TieWordEmbeddings {
		t.Error("tie_word_embeddings at the top was lost")
	}
	if rp := cfg.RopeParameters; rp == nil || rp.TypeName() != "yarn" || rp.Llama4ScalingBeta != 0.1 || rp.MscaleAllDim != 1 {
		t.Errorf("rope_parameters %+v", rp)
	}
}

// A plain Llama config reads as it always did.
func TestALlamaConfigReadsAsBefore(t *testing.T) {
	cfg, err := parseConfig([]byte(`{"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32,
		"rope_theta": 500000.0, "rope_scaling": {"rope_type": "llama3", "factor": 8.0}}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.RopeTheta != 500000 || cfg.RopeScaling == nil || cfg.RopeParameters != nil || cfg.HeadDimConfig != 0 {
		t.Errorf("%+v", cfg)
	}
}
