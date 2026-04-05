drop database if exists   DepressionDetection;
create database DepressionDetection;
use DepressionDetection;

create table users (
    id INT PRIMARY KEY AUTO_INCREMENT, 
    name VARCHAR(225),
    email VARCHAR(50), 
    password VARCHAR(50)
    );
