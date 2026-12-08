\getenv writer_password NORM_STATS_PASSWORD
CREATE ROLE norm_stats_app LOGIN PASSWORD :'writer_password' IN ROLE norm_stats_writer;
