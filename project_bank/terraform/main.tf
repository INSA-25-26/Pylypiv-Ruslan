terraform {
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 4.0"
    }
  }
}

provider "google" {
  project = "credit-predictor-project"
  region  = "europe-central2"
  zone    = "europe-central2-a"
}

resource "google_compute_instance" "default" {
  name         = "credit-predictor-vm"
  machine_type = "e2-micro"

  tags = ["allow-web-access"]

  boot_disk {
    initialize_params {
      image = "ubuntu-os-cloud/ubuntu-2204-lts"
      size  = 20
    }
  }

  network_interface {
    network = "default"

    access_config {}
  }

  metadata = {
    ssh-keys = "ubuntu:${file("~/.ssh/id_google.pub")}"
  }
}

resource "google_compute_firewall" "allow_ports" {
  name    = "credit-predictor-allow-ports"
  network = "default"

  allow {
    protocol = "tcp"
    ports    = ["22", "8000", "9090", "3000"]
  }

  source_ranges = ["0.0.0.0/0"]
  target_tags   = ["allow-web-access"]
}

output "vm_external_ip" {
  value = google_compute_instance.default.network_interface[0].access_config[0].nat_ip
}