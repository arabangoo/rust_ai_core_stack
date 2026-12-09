#!/usr/bin/env bash
# Regenerates tests/fixtures/estate with OpenSSL 3.5 or later (ML-DSA support is required).
# The generated files are committed; run this only to rebuild them.
# No private key is ever written under estate/: keys made here stay in a temporary
# folder that is deleted on exit. The tests create stand-in key material at run time
# in a temporary copy of the estate (tests/estate.rs, `prepared_estate`).
set -euo pipefail
# Git Bash on Windows rewrites "/CN=..." into a file path unless this is set.
export MSYS_NO_PATHCONV=1
cd "$(dirname "$0")"
command -v openssl >/dev/null
openssl version | grep -Eq 'OpenSSL 3\.([5-9]|[1-9][0-9])|OpenSSL [4-9]' || { echo "OpenSSL 3.5+ required"; exit 1; }

E=estate
rm -rf "$E"
mkdir -p "$E"/{certs,site-a,site-b,nginx,apache,haproxy,openssl,java,docs,csr}
T=.tmp-estate
rm -rf "$T"; mkdir -p "$T"
trap 'rm -rf "$T"' EXIT
D=3650

# Planted certificates
openssl req -x509 -newkey rsa:2048 -sha256 -nodes -keyout "$T/rsa.key" -out "$E/certs/rsa2048-sha256.pem" -days $D -subj "/CN=rsa.example.test" 2>/dev/null
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -sha256 -nodes -keyout "$T/ec.key" -out "$E/certs/ec-p256.pem" -days $D -subj "/CN=ec.example.test" 2>/dev/null
openssl req -x509 -newkey ed25519 -nodes -keyout "$T/ed.key" -out "$E/certs/ed25519.pem" -days $D -subj "/CN=ed.example.test" 2>/dev/null
openssl req -x509 -newkey ML-DSA-65 -nodes -keyout "$T/mldsa.key" -out "$E/certs/mldsa65.pem" -days $D -subj "/CN=mldsa.example.test" 2>/dev/null
openssl x509 -in "$E/certs/ec-p256.pem" -outform DER -out "$E/certs/ec-p256.der"

# One certificate, two service locations
cp "$E/certs/rsa2048-sha256.pem" "$E/site-a/server.crt"
cp "$E/certs/rsa2048-sha256.pem" "$E/site-b/server.crt"

# A certificate whose body is damaged
{ echo "-----BEGIN CERTIFICATE-----"; echo "MIIBdGhpcyBpcyBub3QgYSBjZXJ0aWZpY2F0ZQ=="; echo "-----END CERTIFICATE-----"; } > "$E/certs/broken.pem"

# Decoys: text that looks like crypto but is not configuration or certificate material
openssl req -new -newkey rsa:2048 -nodes -keyout "$T/csr.key" -out "$E/csr/request.pem" -subj "/CN=csr.example.test" 2>/dev/null
cat > "$E/docs/notes.md" <<'MD'
# Migration notes
The old proxy used `ssl_ciphers ECDHE-RSA-AES128-GCM-SHA256;` and RSA certificates.
-----BEGIN CERTIFICATE-----
not a certificate, just a pasted fragment in a document
-----END CERTIFICATE-----
MD

cat > "$E/nginx/nginx.conf" <<'CONF'
http {
    server {
        listen 443 ssl;
        ssl_certificate     ../site-a/server.crt;
        ssl_protocols       TLSv1.2 TLSv1.3;
        ssl_ciphers         ECDHE-ECDSA-AES128-GCM-SHA256:ECDHE-RSA-AES256-GCM-SHA384:DHE-RSA-AES128-GCM-SHA256:AES128-GCM-SHA256:!aNULL;
        ssl_ecdh_curve      X25519MLKEM768:X25519:prime256v1;
        # ssl_ecdh_curve    secp384r1;   commented out, must not be reported
    }
}
CONF

cat > "$E/apache/ssl.conf" <<'CONF'
<VirtualHost *:443>
    SSLEngine on
    SSLProtocol all -SSLv3 -TLSv1 -TLSv1.1
    SSLCipherSuite HIGH:!aNULL:!MD5
    SSLOpenSSLConfCmd Groups secp384r1:ffdhe2048
</VirtualHost>
CONF

cat > "$E/haproxy/haproxy.cfg" <<'CONF'
global
    ssl-default-bind-ciphers ECDHE-RSA-AES128-GCM-SHA256
    ssl-default-bind-curves X25519MLKEM768:SecP384r1MLKEM1024
    ssl-default-bind-options ssl-min-ver TLSv1.2

frontend web
    bind :443 ssl crt /etc/haproxy/site.pem curves X448
CONF

cat > "$E/openssl/openssl.cnf" <<'CONF'
openssl_conf = default_conf

[default_conf]
ssl_conf = ssl_sect

[ssl_sect]
system_default = system_default_sect

[system_default_sect]
MinProtocol = TLSv1.2
Groups = X25519MLKEM768:X25519:secp256r1
SignatureAlgorithms = ECDSA+SHA256:RSA-PSS+SHA256:ed25519:mldsa65
CONF

cat > "$E/java/java.security" <<'CONF'
# Excerpt of a JDK java.security file
jdk.tls.disabledAlgorithms=SSLv3, TLSv1, TLSv1.1, RC4, DES, \
    MD5withRSA, DH keySize < 1024
jdk.tls.namedGroups=x25519, secp256r1, \
    ffdhe3072
CONF

# Added to make-estate.sh: SSH and Kubernetes inputs. Public keys only.
mkdir -p "$E"/ssh "$E"/kube
cat > "$E/ssh/sshd_config" <<'CONF'
# OpenSSH server
Port 22
HostKey /etc/ssh/ssh_host_ed25519_key
KexAlgorithms mlkem768x25519-sha256,sntrup761x25519-sha512@openssh.com,curve25519-sha256,ecdh-sha2-nistp256,diffie-hellman-group14-sha256
HostKeyAlgorithms ssh-ed25519,rsa-sha2-512
PubkeyAcceptedAlgorithms=+ssh-rsa
# KexAlgorithms diffie-hellman-group1-sha1   commented out, must not be reported
CONF
ssh-keygen -q -t ed25519 -N "" -C "host" -f "$T/hk" >/dev/null
cp "$T/hk.pub" "$E/ssh/ssh_host_ed25519_key.pub"
ssh-keygen -q -t rsa -b 3072 -N "" -C "ops@example.test" -f "$T/uk" >/dev/null
ssh-keygen -q -t ecdsa -b 384 -N "" -C "" -f "$T/kh" >/dev/null
{ echo "# authorized keys"; printf 'from="10.0.0.0/8",no-pty %s\n' "$(cat "$T/uk.pub")"; } > "$E/ssh/authorized_keys"
printf 'git.example.test,10.0.0.5 %s\n' "$(cut -d' ' -f1,2 "$T/kh.pub")" > "$E/ssh/known_hosts"

# Kubernetes TLS Secret: tls.crt holds a real certificate; tls.key holds a placeholder,
# never a key. The scanner records tls.key without decoding it.
CRT_B64=$(base64 -w0 < "$E/certs/ec-p256.pem")
cat > "$E/kube/tls-secret.yaml" <<YAML
apiVersion: v1
kind: Secret
metadata:
  name: web-tls
type: kubernetes.io/tls
data:
  tls.crt: ${CRT_B64}
  tls.key: UkVEQUNURUQ=
YAML
cat > "$E/kube/certificate.yaml" <<'YAML'
apiVersion: cert-manager.io/v1
kind: Certificate
metadata:
  name: api
spec:
  secretName: api-tls
  dnsNames: ["api.example.test"]
  privateKey:
    algorithm: ECDSA
    size: 384
  issuerRef:
    name: internal-ca
    kind: ClusterIssuer
YAML
# Decoy: an application config that mentions an algorithm but is not cert-manager
cat > "$E/kube/app-config.yaml" <<'YAML'
app:
  jwt:
    algorithm: RSA
    size: 1024
YAML

echo "estate regenerated under $(pwd)/$E"
