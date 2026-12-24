variable "API_IMAGE" {
  default = "jr-autorag-api:local"
}

variable "WEB_IMAGE" {
  default = "jr-autorag-web:local"
}

variable "WRITE_GHA_CACHE" {
  default = "false"
}

group "default" {
  targets = ["api", "web"]
}

target "api" {
  context    = "api"
  dockerfile = "Dockerfile"
  tags       = [API_IMAGE]
  cache-from = ["type=gha,scope=api"]
  cache-to   = WRITE_GHA_CACHE == "true" ? ["type=gha,mode=max,scope=api"] : []
}

target "web" {
  context    = "."
  dockerfile = "Dockerfile.web"
  tags       = [WEB_IMAGE]
  cache-from = ["type=gha,scope=web"]
  cache-to   = WRITE_GHA_CACHE == "true" ? ["type=gha,mode=max,scope=web"] : []
}
