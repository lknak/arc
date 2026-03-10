# sudo docker build -t arc:base -f Dockerfile_base .
sudo docker build -t arc:submission -f Dockerfile_update .
# sudo docker save arc:submission > arc_submission.tar